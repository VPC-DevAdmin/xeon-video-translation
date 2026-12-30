"""Accent by written instruction, CosyVoice3, speaker's own English reference."""
import json, random, sys, time
from pathlib import Path
import numpy as np, soundfile as sf, torch
from cosyvoice.cli.cosyvoice import CosyVoice3
OUT = Path('/jobs/exp-accent-dec19'); OUT.mkdir(exist_ok=True)
REF = '/jobs/exp-gu-dec18/ref-clip.wav'
voice = CosyVoice3('/models/cosyvoice3-oct8', fp16=False, load_trt=False, load_vllm=False)
LINES = json.load(open('/w/lines.json'))
ACCENTS = json.load(open('/w/accents.json'))
rows = []
for accent, spec in ACCENTS.items():
    for li, plain in enumerate(LINES['plain']):
        variants = [('same', plain)]
        if accent in LINES: variants.append(('reworded', LINES[accent][li]))
        for wording, text in variants:
            for seed in (11, 22):
                random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
                name = f'cosy-{accent}-{wording}-l{li}-s{seed}.wav'
                t = time.time()
                try:
                    if spec:
                        parts = list(voice.inference_instruct2(text, 'You are a helpful assistant. ' + spec + '<|endofprompt|>', REF, stream=False))
                    else:
                        parts = list(voice.inference_cross_lingual('You are a helpful assistant.<|endofprompt|>' + text, REF, stream=False))
                    wave = torch.cat([p['tts_speech'] for p in parts], dim=1).squeeze(0).float().cpu().numpy()
                    sf.write(OUT / name, wave, voice.sample_rate, subtype='PCM_16')
                    rows.append(dict(file=name, accent=accent, wording=wording, line=li, seed=seed, text=text, seconds=round(len(wave) / voice.sample_rate, 2), made_in=round(time.time() - t, 2)))
                except Exception as e:
                    rows.append(dict(file=name, error=repr(e)[:300]))
                print(json.dumps(rows[-1]), flush=True)
json.dump(rows, open(OUT / 'cosy-rows.json', 'w'), indent=1)
