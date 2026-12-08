"""Client for the maya2-native CUDA voice service: cloned-voice speech in Indian languages.

The quality voice path (`tts_moss`) hands a line here when its language is one of
`languages()`. The model clones from a short clip and that clip's exact transcript,
so the job's voice reference is cut to its opening sentences and transcribed once.
"""
import hashlib
import json
from pathlib import Path
import secrets
import subprocess
import threading
import urllib.error
import urllib.request

from ..config import settings

POLICY = 'maya2-native-cuda-v1'
# What the model card lists. Which of them jobs are sent here for is `languages()`.
MODEL_LANGUAGES = {'as', 'bn', 'en', 'gu', 'hi', 'kn', 'ml', 'mr', 'or', 'pa', 'ta', 'te'}
# The model card asks for 3 to 10 seconds.
CLIP_SECONDS = (3.0, 9.5)
# The model has no pace control. A take is brought to the duration asked for by changing
# its tempo, within these bounds (take seconds / target seconds); past them the bound is
# used and the pipeline's timing screen judges what is left.
TEMPO = (0.87, 1.25)

_references = {}
_references_lock = threading.Lock()


def languages():
    listed = {value.strip().lower() for value in settings.tts_maya_languages.split(',') if value.strip()}
    return listed & MODEL_LANGUAGES


def clip_span(words, total):
    """(start, end, text) of the reference to clone from: whole words from the first one,
    ending at a sentence end when one falls inside the allowed length, else at the last
    word that fits. `words` is [(start, end, text)]."""
    words = [w for w in words if w[2].strip()]
    if not words:
        raise RuntimeError('The voice reference has no recognisable speech to clone from')
    start = max(0.0, words[0][0] - 0.1)
    kept = [w for w in words if w[1] - start <= CLIP_SECONDS[1]] or words[:1]
    sentence = [i for i, w in enumerate(kept) if w[2].strip()[-1:] in '.!?' and w[1] - start >= CLIP_SECONDS[0]]
    if sentence:
        kept = kept[:sentence[-1] + 1]
    end = min(total, kept[-1][1] + 0.15)
    return start, end, ''.join(w[2] for w in kept).strip()


def reference(path):
    """(clip path, its transcript, its language) for a voice reference, made once per file."""
    path = Path(path)
    stat = path.stat()
    key = (str(path), stat.st_mtime_ns, stat.st_size)
    with _references_lock:
        if key in _references:
            return _references[key]
        import soundfile as sf
        from .transcribe import _get_model
        audio, rate = sf.read(str(path), dtype='float32', always_2d=True)
        audio = audio.mean(axis=1)
        segments, info = _get_model().transcribe(str(path), beam_size=5, word_timestamps=True,
            vad_filter=False, condition_on_previous_text=False)
        words = [(w.start, w.end, w.word) for s in segments for w in (getattr(s, 'words', None) or [])]
        start, end, text = clip_span(words, len(audio) / rate)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()[:12]
        clip = path.with_name(f'{path.stem}.maya-{digest}.wav')
        sf.write(str(clip), audio[int(start * rate):int(end * rate)], rate, subtype='PCM_16')
        # The model takes a reference in one of its own languages; any other is described as English.
        language = info.language if info.language in MODEL_LANGUAGES else 'en'
        _references[key] = (clip, text, language)
        return _references[key]


def _post(route, payload):
    request = urllib.request.Request(settings.tts_maya_url.rstrip('/') + route,
        data=json.dumps(payload).encode(), headers={'Content-Type': 'application/json'})
    try:
        with urllib.request.urlopen(request, timeout=settings.tts_maya_timeout_seconds) as response:
            return json.load(response)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f'maya2 CUDA service rejected speech: {exc.read().decode()[:1000]}') from exc
    except (OSError, ValueError) as exc:
        raise RuntimeError(f'maya2 CUDA service unavailable: {exc}') from exc


def _verified(report, output, seed):
    path = Path(output)
    if (report.get('policy') != POLICY or report.get('model_revision') != settings.tts_maya_revision
        or report.get('seed') != seed or report.get('device') != 'cuda' or report.get('cpu_offload') is not False
        or not path.is_file() or report.get('sha256') != hashlib.sha256(path.read_bytes()).hexdigest()):
        raise RuntimeError('Unverified maya2 output or incompatible GPU service')
    return report


def tempo_for(seconds, target):
    """The tempo change that brings a take of `seconds` to `target`, or None when it is
    already within 3% or no target was given."""
    if not target or seconds <= 0:
        return None
    ratio = seconds / target
    if abs(ratio - 1) <= .03:
        return None
    return min(TEMPO[1], max(TEMPO[0], ratio))


def _paced(output, target):
    import soundfile as sf
    path = Path(output)
    tempo = tempo_for(sf.info(str(path)).duration, target)
    if tempo is None:
        return None
    fitted = path.with_name(path.stem + '.paced.wav')
    # atempo: the same filter the pipeline fits other voices with.
    done = subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', str(path), '-filter:a', f'atempo={tempo:.4f}',
                           '-c:a', 'pcm_s16le', str(fitted)], capture_output=True)
    if done.returncode or not fitted.is_file():
        fitted.unlink(missing_ok=True)
        raise RuntimeError(f'Could not pace maya2 speech: {done.stderr.decode(errors="replace")[-300:]}')
    fitted.replace(path)
    return round(tempo, 4)


def _line(text, language, voice_reference):
    clip, clip_text, clip_language = reference(voice_reference)
    return {'text': text, 'language': language, 'reference_path': str(clip),
            'reference_text': clip_text, 'reference_language': clip_language}


def synthesize(text, language, voice_reference, output, *, target_seconds=None, seed=None):
    seed = secrets.randbelow(2**31) if seed is None else seed
    result = _post('/synthesize', {**_line(text, language, voice_reference), 'output_path': str(output), 'seed': seed})
    if result.get('status') != 'ok' or result.get('output_path') != str(Path(output)):
        raise RuntimeError('Unverified maya2 output or incompatible GPU service')
    report = _verified(result.get('report') or {}, output, seed)
    return {**report, 'tempo': _paced(output, target_seconds)}


def synthesize_many(text, language, voice_reference, takes, *, target_seconds=None):
    """Takes of one line that differ only in seed. `takes` is [(output, seed)]."""
    result = _post('/synthesize-batch', {**_line(text, language, voice_reference),
        'takes': [{'seed': seed, 'output_path': str(output)} for output, seed in takes]})
    reports = result.get('reports') or []
    if result.get('status') != 'ok' or len(reports) != len(takes):
        raise RuntimeError('Unverified maya2 output or incompatible GPU service')
    return [{**_verified(report, output, seed), 'tempo': _paced(output, target_seconds)}
            for (output, seed), report in zip(takes, reports)]
