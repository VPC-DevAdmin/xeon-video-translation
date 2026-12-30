"""Revoice every accent take as Speaker (CosyVoice3 voice conversion)."""
import glob, json, os
from pathlib import Path
import soundfile as sf, torch
from cosyvoice.cli.cosyvoice import CosyVoice3
OUT = Path('/jobs/exp-accent-dec19/ref'); PROMPT = '/jobs/exp-gu-dec18/ref-12s.wav'
voice = CosyVoice3('/models/cosyvoice3-oct8', fp16=False, load_trt=False, load_vllm=False)
n = 0
for f in sorted(glob.glob(str(OUT / 'cosy-*.wav')) + glob.glob(str(OUT / 'moss-*.wav'))):
    try:
        parts = list(voice.inference_vc(f, PROMPT, stream=False))
        wave = torch.cat([p['tts_speech'] for p in parts], dim=1).squeeze(0).float().cpu().numpy()
        sf.write(OUT / ('asspeaker-' + os.path.basename(f)), wave, voice.sample_rate, subtype='PCM_16'); n += 1
    except Exception as e: print(os.path.basename(f), 'ERR', repr(e)[:200], flush=True)
print('revoiced', n)
