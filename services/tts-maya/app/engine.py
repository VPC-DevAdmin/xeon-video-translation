"""maya2-native on CUDA: one engine, many requests at once (the engine batches them)."""
from collections import OrderedDict
import hashlib
import os
from pathlib import Path
import threading
import time

import soundfile as sf
import torch

POLICY = 'maya2-native-cuda-v1'
SOURCE_COMMIT = 'c6b376868e268551d065c4206193e96257bef4a1'
SAMPLE_RATE = 24000
# The languages the model card lists.
LANGUAGES = {'as': 'Assamese', 'bn': 'Bengali', 'en': 'English', 'gu': 'Gujarati', 'hi': 'Hindi', 'kn': 'Kannada',
             'ml': 'Malayalam', 'mr': 'Marathi', 'or': 'Odia', 'pa': 'Punjabi', 'ta': 'Tamil', 'te': 'Telugu'}
VOICES_KEPT = 32


def _revision(model):
    """The cached snapshot the weights were read from."""
    from huggingface_hub import constants
    snapshots = Path(constants.HF_HUB_CACHE) / ('models--' + model.replace('/', '--')) / 'snapshots'
    found = sorted(p.name for p in snapshots.iterdir()) if snapshots.is_dir() else []
    if len(found) != 1:
        raise RuntimeError(f'Expected one cached snapshot of {model}, found {found}')
    return found[0]


class Engine:
    def __init__(self):
        if not torch.cuda.is_available():
            raise RuntimeError('maya2-native needs CUDA; there is no CPU path')
        from maya3 import Maya3TTS
        model = os.environ.get('MAYA_MODEL', 'maya-research/maya2-native')
        self.revision = _revision(model)
        self.tts = Maya3TTS.from_pretrained(model, max_seats=int(os.environ.get('MAYA_SEATS', '8')))
        self.gpu = torch.cuda.get_device_name(0)
        self._voices = OrderedDict()
        self._voices_lock = threading.Lock()

    def _voice(self, reference, text, language, conditioning='clone', prime=None, prime_text=None, prime_language=None):
        """A registered voice for this reference clip; the engine keeps its prompt ready.

        clone: the clip and its words lead the prompt, so the take follows the clip's voice
            and also the way it speaks (a clip in another language brings that accent along).
        voiceprint: only the speaker embedding of the clip; the model pronounces the target
            language its own way, in a voice that resembles the clip less.
        primed: a clip of the target language (`prime`) leads the prompt in place of the
            reference clip, with the reference's speaker embedding.
        """
        data = Path(reference).read_bytes()
        parts = [data, text.encode(), language.encode(), conditioning.encode()]
        if conditioning == 'primed':
            parts += [Path(prime).read_bytes(), prime_text.encode(), prime_language.encode()]
        key = 'ref-' + hashlib.sha256(b'\0'.join(parts)).hexdigest()[:24]
        with self._voices_lock:
            if key in self._voices:
                self._voices.move_to_end(key)
                return key
            if conditioning == 'voiceprint':
                self.tts.register_voice(key, ref_audio=str(reference), mode='spk')
            elif conditioning == 'primed':
                from maya3.api import load_audio
                wave = load_audio(str(reference))
                speaker = self.tts.engine.call(lambda: self.tts._embed(wave))
                self.tts.register_voice(key, ref_audio=str(prime), ref_text=prime_text, lang=prime_language, ecapa=speaker)
            else:
                self.tts.register_voice(key, ref_audio=str(reference), ref_text=text, lang=language)
            self._voices[key] = True
            while len(self._voices) > VOICES_KEPT:
                old, _ = self._voices.popitem(last=False)
                self.tts.remove_voice(old)
        return key

    def render(self, *, text, language, reference, reference_text, reference_language, output, seed,
               conditioning='clone', prime=None, prime_text=None, prime_language=None):
        started = time.monotonic()
        voice = self._voice(reference, reference_text, reference_language, conditioning, prime, prime_text, prime_language)
        audio = self.tts.generate(text, lang=language, voice=voice, normalize=True, seed=seed)
        if audio is None or len(audio) < SAMPLE_RATE // 5:
            raise ValueError('The model produced no speech for this line')
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(output), audio, SAMPLE_RATE, subtype='PCM_16')
        return {'policy': POLICY, 'model_revision': self.revision, 'source_commit': SOURCE_COMMIT, 'seed': seed,
                'language': language, 'reference_language': reference_language, 'conditioning': conditioning,
                'device': 'cuda', 'cpu_offload': False,
                'sample_rate': SAMPLE_RATE, 'seconds': round(len(audio) / SAMPLE_RATE, 3),
                'elapsed_seconds': round(time.monotonic() - started, 3),
                'sha256': hashlib.sha256(output.read_bytes()).hexdigest()}
