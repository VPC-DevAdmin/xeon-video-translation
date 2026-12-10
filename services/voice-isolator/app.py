"""Splits a recording into the speaker and everything else around them.

POST /separate {"audio_path", "output_dir"} writes two files of the same length
and rate as the input into output_dir (both inside the job volume):

  vocals.wav      the foreground voice, for cloning from a clean reference
  background.wav  the input minus that voice: the room, kept under the dub

The two sum back to the mono input. The model keeps the loudest voice and
removes quieter ones; it does not pick a speaker by identity.
"""
import os
import threading
import time
from pathlib import Path

import torch
from fastapi import FastAPI, HTTPException
from inworld import voice_isolation
from pydantic import BaseModel

ROOT = Path(os.environ.get("JOB_ARTIFACTS_DIR", "/jobs")).resolve()
MODEL = os.environ.get("VOICE_ISOLATOR_MODEL", "inworld/voice-isolator")
DEVICE = os.environ.get("DEVICE", "cuda")
if DEVICE == "cuda" and not torch.cuda.is_available():
    raise RuntimeError("voice isolator requires CUDA; no CPU fallback")

app = FastAPI()
_lock = threading.Lock()
_isolator = voice_isolation.VoiceIsolator(MODEL, device=DEVICE)


class Separate(BaseModel):
    audio_path: str
    output_dir: str


def _inside(value):
    result = Path(value).resolve()
    if not result.is_relative_to(ROOT) or result == ROOT:
        raise HTTPException(400, "artifact path outside job volume")
    return result


@app.get("/health")
@app.get("/ready")
def ready():
    return {"status": "ok", "model": MODEL, "device": DEVICE}


@app.post("/separate")
def separate(body: Separate):
    source, destination = _inside(body.audio_path), _inside(body.output_dir)
    if not source.is_file():
        raise HTTPException(404, "source audio missing")
    destination.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    with _lock:
        wav, rate = voice_isolation.load_audio(str(source))
        try:
            voice = _isolator.isolate(wav, rate).cpu()
        finally:
            # It shares a card with the renderer and the voices and runs once per job,
            # before them: hand its working memory back as soon as it is done.
            if DEVICE == "cuda":
                torch.cuda.empty_cache()
    vocals, background = destination / "vocals.wav", destination / "background.wav"
    voice_isolation.save_audio(str(vocals), voice, rate, subtype="FLOAT")
    voice_isolation.save_audio(str(background), wav - voice, rate, subtype="FLOAT")
    return {"vocals": str(vocals), "background": str(background), "sample_rate": rate,
            "model": MODEL, "device": DEVICE, "seconds": round(time.perf_counter() - started, 3)}
