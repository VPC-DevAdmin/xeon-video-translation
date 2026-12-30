"""Accent from a real reference speaker (VCTK, CC BY 4.0): build references, speak lines with CosyVoice3."""
import json, random, time
from pathlib import Path
import numpy as np, soundfile as sf, torch, torchaudio.functional as AF
from cosyvoice.cli.cosyvoice import CosyVoice3
OUT = Path('/jobs/exp-accent-dec19/ref'); OUT.mkdir(parents=True, exist_ok=True)
V = Path('/w/vctk')
SPEAKERS = json.load(open('/w/speakers.json'))
LINES = json.load(open('/w/lines.json'))
refs = {}
for sp, meta in SPEAKERS.items():
    parts, texts = [], []
    for n in ('003', '004', '005'):
        f = V / f'wav48_silence_trimmed/{sp}/{sp}_{n}_mic1.flac'
        if not f.exists(): continue
        d, r = sf.read(f, dtype='float32'); parts += [d, np.zeros(int(r * .25), 'float32')]
        t = V / f'txt/{sp}/{sp}_{n}.txt'
        t = t if t.exists() else V / f'txt/p243/p243_{n}.txt'
        texts.append(' '.join(t.read_text().split()).replace(' ,', ','))
    wave = np.concatenate(parts[:-1])
    wave = AF.resample(torch.from_numpy(wave), r, 24000).numpy(); wave *= .9 / np.abs(wave).max()
    sf.write(OUT / f'reference-{sp}.wav', wave, 24000, subtype='PCM_16')
    refs[sp] = dict(path=str(OUT / f'reference-{sp}.wav'), text=' '.join(texts), seconds=round(len(wave) / 24000, 1), **meta)
json.dump(refs, open(OUT / 'refs.json', 'w'), indent=1); print(json.dumps({k: v['seconds'] for k, v in refs.items()}), flush=True)
voice = CosyVoice3('/models/cosyvoice3-oct8', fp16=False, load_trt=False, load_vllm=False)
rows = []
for sp, ref in refs.items():
    for li, plain in enumerate(LINES['plain']):
        variants = [('same', plain)] + ([('reworded', LINES[ref['wording']][li])] if ref.get('wording') in LINES else [])
        for wording, text in variants:
            for seed in (11, 22):
                random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
                name = f'cosy-{ref["accent"]}-{sp}-{wording}-l{li}-s{seed}.wav'
                try:
                    parts = list(voice.inference_zero_shot(text, 'You are a helpful assistant.<|endofprompt|>' + ref['text'], ref['path'], stream=False))
                    wave = torch.cat([p['tts_speech'] for p in parts], dim=1).squeeze(0).float().cpu().numpy()
                    sf.write(OUT / name, wave, voice.sample_rate, subtype='PCM_16')
                    rows.append(dict(file=name, speaker=sp, accent=ref['accent'], wording=wording, line=li, seed=seed, text=text, seconds=round(len(wave) / voice.sample_rate, 2)))
                except Exception as e: rows.append(dict(file=name, error=repr(e)[:300]))
                print(json.dumps(rows[-1]), flush=True)
json.dump(rows, open(OUT / 'cosy-rows.json', 'w'), indent=1)
