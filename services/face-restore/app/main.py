"""Warm FlashVSR+ service: enlarges a face-crop clip with restored fine detail.

Frames travel as .npy files on the shared job volume (no video codec in between).
The caller decides how much of the result to use; this service only restores.
"""
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

ROOT = Path(os.environ.get("FLASHVSR_ROOT", "/opt/flashvsr_plus"))
sys.path.insert(0, str(ROOT))
MODE = os.environ.get("FLASHVSR_MODE", "base")
# 4 is the model's fastest setting; 2 or 1 follow fast motion more faithfully.
TEMPORAL_COMPRESSION = int(os.environ.get("FLASHVSR_TEMPORAL_COMPRESSION", "4"))
JOBS = Path(os.environ.get("JOB_ARTIFACTS_DIR", "/jobs")).resolve()

app = FastAPI()
_lock = threading.Lock()
_pipeline = None
_loaded_seconds = None


def pipeline():
    global _pipeline, _loaded_seconds
    if _pipeline is None:
        from inference.pipeline import build_inference_pipeline
        from inference.presets import model_paths_for_mode, stream_config_for_mode
        started = time.perf_counter()
        config = stream_config_for_mode(MODE, device="cuda:0", temporal_compression=TEMPORAL_COMPRESSION,
                                        attn_kernel=os.environ.get("FLASHVSR_ATTN", "triton_block_sparse"))
        torch.cuda.set_device(0)
        _pipeline = build_inference_pipeline(config, model_paths_for_mode(ROOT, MODE, None))
        torch.cuda.synchronize()
        _loaded_seconds = time.perf_counter() - started
    return _pipeline


@app.on_event("startup")
def warm():
    pipeline()


@app.get("/health")
def health():
    return {"status": "ok", "model": "flashvsr-plus", "mode": MODE, "temporal_compression": TEMPORAL_COMPRESSION,
            "loaded": _pipeline is not None, "load_seconds": _loaded_seconds, "device": "cuda"}


class RestoreRequest(BaseModel):
    input_path: str      # .npy, uint8, (frames, 3, H, W) RGB
    output_path: str     # .npy, uint8, (frames, 3, size, size) RGB
    size: int = 1024     # must be a multiple of 128


def _inside_jobs(value):
    path = Path(value).resolve()
    if JOBS not in path.parents:
        raise HTTPException(400, "paths must be inside the job volume")
    return path


@app.post("/restore")
def restore(req: RestoreRequest):
    from inference.request import InferenceRequest
    source, target = _inside_jobs(req.input_path), _inside_jobs(req.output_path)
    if req.size % 128 or not 256 <= req.size <= 2048:
        raise HTTPException(400, "size must be a multiple of 128 between 256 and 2048")
    frames = np.load(source)
    if frames.ndim != 4 or frames.shape[1] != 3 or frames.dtype != np.uint8:
        raise HTTPException(400, "expected uint8 frames shaped (frames, 3, H, W)")
    count = len(frames)
    clip = torch.from_numpy(frames).float().div(127.5).sub(1.0).permute(1, 0, 2, 3).unsqueeze(0)
    started = time.perf_counter()
    with _lock, torch.inference_mode():
        torch.cuda.reset_peak_memory_stats()
        result = pipeline().infer(InferenceRequest(lq_video=clip, height=req.size, width=req.size, fps=25.0),
                                  progress=lambda message: None)
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated()
    video = result.video
    if video is None:
        raise HTTPException(500, "model returned no frames")
    if video.ndim == 5:
        video = video[0]
    if video.shape[0] == 3 and video.shape[1] != 3:
        video = video.permute(1, 0, 2, 3)
    out = video.float().add(1.0).mul(127.5).round().clamp(0, 255).byte().cpu().numpy()
    if len(out) < count:
        # The streaming model can end a few frames short; hold the last frame so
        # the caller's timeline is intact (it blends detail only, so this is benign).
        out = np.concatenate([out, np.repeat(out[-1:], count - len(out), axis=0)])
    out = out[:count]
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".partial.npy")
    np.save(temporary, out)
    os.replace(temporary, target)
    seconds = time.perf_counter() - started
    return {"frames": count, "model_frames": int(video.shape[0]), "size": req.size, "seconds": seconds,
            "frames_per_second": count / seconds, "peak_torch_bytes": int(peak), "model": "flashvsr-plus", "mode": MODE,
            "temporal_compression": TEMPORAL_COMPRESSION, "device": "cuda"}
