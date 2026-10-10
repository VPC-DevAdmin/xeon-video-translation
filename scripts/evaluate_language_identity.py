#!/usr/bin/env python3
"""CUDA XTTS speaker-encoder comparison; an identity diagnostic, not a rating."""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, required=True)
    args = parser.parse_args()
    from TTS.tts.configs.xtts_config import XttsConfig
    from TTS.tts.models.xtts import Xtts
    import torch
    import soundfile as sf
    # Load the existing local checkpoint directly. The model-name convenience
    # loader can query an upstream registry despite offline Hugging Face flags.
    root = Path('/models/coqui-tts/tts/tts_models--multilingual--multi-dataset--xtts_v2')
    print('Loading local CUDA speaker encoder', flush=True)
    config = XttsConfig()
    config.load_json(str(root/'config.json'))
    model = Xtts.init_from_config(config)
    model.load_checkpoint(config, checkpoint_dir=str(root), eval=True)
    # Xtts overrides cuda() without returning self.
    model.cuda()
    model.eval()
    if model.device.type != 'cuda':
        raise RuntimeError('Identity measurement requires CUDA')

    def embed(path):
        data, rate = sf.read(path, dtype='float32', always_2d=True)
        wave = torch.from_numpy(data.mean(1)).to(model.device).unsqueeze(0)
        with torch.inference_mode():
            return model.get_speaker_embedding(wave, rate).flatten()
    manifest = json.loads((args.results / 'manifest.json').read_text())
    references = {}
    for speaker, ref in manifest['references'].items():
        if hashlib.sha256(Path(ref['path']).read_bytes()).hexdigest() != ref['sha256']:
            raise ValueError('Reference checksum changed')
        references[speaker] = embed(Path(ref['path']))
    encoder = model.hifigan_decoder.speaker_encoder
    if any(p.device.type != 'cuda' for p in encoder.parameters()):
        raise RuntimeError('Speaker encoder is not fully on CUDA')
    scores = []
    for path in sorted(args.results.glob('*.evaluation.json')):
        record = json.loads(path.read_text())
        audio = Path(record['request']['output_path'])
        if hashlib.sha256(audio.read_bytes()).hexdigest() != record['synthesis']['report']['sha256']:
            raise ValueError('Generated audio checksum changed')
        embedding = embed(audio)
        similarities = {speaker:float(torch.nn.functional.cosine_similarity(embedding, ref, dim=0))
                        for speaker, ref in references.items()}
        intended = record['speaker']
        own = similarities[intended]
        other = max(v for k, v in similarities.items() if k != intended)
        scores.append({'case':path.stem.removesuffix('.evaluation'), 'language':record['language'],
            'speaker':intended, 'cosine_similarity':own, 'other_speaker_similarity':other,
            'identity_margin':own-other, 'audio_sha256':record['synthesis']['report']['sha256']})
        print(json.dumps(scores[-1]), flush=True)
    (args.results / 'speaker-identity.json').write_text(json.dumps({
        'policy':'xtts-resident-cuda-speaker-encoder-v1', 'device':'cuda',
        'model_sha256':hashlib.sha256((root/'model.pth').read_bytes()).hexdigest(),
        'cpu_offload':False, 'is_human_voice_rating':False,
        'caveat':'Similarity is affected by text, language and clip length. Compare long passages and listening; do not use an absolute universal acceptance threshold.',
        'results':scores}, indent=2))


if __name__ == '__main__':
    main()
