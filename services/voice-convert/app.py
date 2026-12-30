"""Gives a spoken take another speaker's voice, keeping its words, timing and pronunciation.

POST /convert {"source_path", "prompt_path", "output_path"}: the speech in source_path,
said in the voice heard in prompt_path, written to output_path at the source's rate
(all inside the job volume). CosyVoice3 voice conversion: speech in, speech out, no text,
so the source's pronunciation of its language is what the listener hears.
"""
import hashlib
import os
import threading
import time
from pathlib import Path

import soundfile as sf
import torch
import torchaudio.functional as audio_ops
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict

POLICY = 'cosyvoice3-voice-conversion-cuda-v1'
ROOT = Path(os.environ.get('JOB_ARTIFACTS_DIR', '/jobs')).resolve()
MODEL_DIR = os.environ.get('COSYVOICE_MODEL_DIR', '/models/cosyvoice3-oct8')
# The model card's limit for a voice prompt.
PROMPT_SECONDS = 30

if not torch.cuda.is_available():
    raise RuntimeError('voice conversion requires CUDA; no CPU fallback')

import onnxruntime as ort
from cosyvoice.cli.cosyvoice import CosyVoice3

_voice = CosyVoice3(MODEL_DIR, fp16=False, load_trt=False, load_vllm=False)
for _attr, _file in (('campplus_session', 'campplus.onnx'), ('speech_tokenizer_session', 'speech_tokenizer_v3.onnx')):
    # Upstream puts these two on the CPU.
    _session = ort.InferenceSession(str(Path(MODEL_DIR) / _file), providers=['CUDAExecutionProvider'])
    if _session.get_providers()[0] != 'CUDAExecutionProvider':
        raise RuntimeError(f'{_attr} did not initialize CUDA')
    setattr(_voice.frontend, _attr, _session)
_lock = threading.Lock()
app = FastAPI(title='CosyVoice3 voice conversion CUDA')


class Convert(BaseModel):
    model_config = ConfigDict(extra='forbid')
    source_path: str
    prompt_path: str
    output_path: str


def _inside(value, exists=True):
    path = Path(value).resolve()
    if path == ROOT or not path.is_relative_to(ROOT) or path.suffix != '.wav':
        raise HTTPException(400, 'WAV paths must be inside JOB_ARTIFACTS_DIR')
    if exists and not path.is_file():
        raise HTTPException(400, f'{path.name} is unavailable')
    return path


@app.get('/ready')
@app.get('/health')
def ready():
    return {'status': 'ok', 'policy': POLICY, 'gpu': torch.cuda.get_device_name(), 'cpu_offload': False}


@app.post('/convert')
def convert(req: Convert):
    source, prompt, output = _inside(req.source_path), _inside(req.prompt_path), _inside(req.output_path, False)
    if output == prompt:
        raise HTTPException(400, 'The output would overwrite the voice prompt')
    rate = sf.info(str(source)).samplerate
    if sf.info(str(prompt)).duration > PROMPT_SECONDS:
        raise HTTPException(400, f'Voice prompts are at most {PROMPT_SECONDS} seconds')
    started = time.monotonic()
    try:
        with _lock, torch.inference_mode():
            parts = [piece['tts_speech'] for piece in _voice.inference_vc(str(source), str(prompt), stream=False)]
            audio = torch.cat(parts, 1)[0].float()
            if _voice.sample_rate != rate:
                audio = audio_ops.resample(audio.cuda(), _voice.sample_rate, rate)
            audio = audio.clamp(-1, 1).cpu().numpy()
    except Exception as exc:
        raise HTTPException(500, f'{type(exc).__name__}: {exc}') from exc
    if len(audio) < rate // 5:
        raise HTTPException(422, 'The conversion produced no speech')
    pending = output.with_name(output.stem + '.converting.wav')
    sf.write(str(pending), audio, rate, subtype='PCM_16')
    pending.replace(output)
    return {'status': 'ok', 'output_path': str(output), 'report': {
        'policy': POLICY, 'device': 'cuda', 'cpu_offload': False, 'sample_rate': rate,
        'seconds': round(len(audio) / rate, 3), 'elapsed_seconds': round(time.monotonic() - started, 3),
        'prompt_sha256': hashlib.sha256(prompt.read_bytes()).hexdigest(),
        'sha256': hashlib.sha256(output.read_bytes()).hexdigest()}}
