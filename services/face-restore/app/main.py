"""Warm FlashVSR+ service: enlarges a face-crop clip with restored fine detail.

Frames travel as .npy files on the shared job volume (no video codec in between).
The caller decides how much of the result to use; this service only restores.
"""
import json
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel

ROOT = Path(os.environ.get("FLASHVSR_ROOT", "/opt/flashvsr_plus"))
sys.path.insert(0, str(ROOT))
MODE = os.environ.get("FLASHVSR_MODE", "base")
# 4 is the model's fastest setting; 2 or 1 follow fast motion more faithfully.
TEMPORAL_COMPRESSION = int(os.environ.get("FLASHVSR_TEMPORAL_COMPRESSION", "4"))
JOBS = Path(os.environ.get("JOB_ARTIFACTS_DIR", "/jobs")).resolve()

# The model's decoder moved each group of frames to the CPU, where joining them,
# rescaling them and converting them to bytes kept ~150 cores busy for seconds per
# clip; restorers working at once slowed one another there. "cuda" leaves the frames
# on the GPU that produced them for the same arithmetic (the output bytes are
# identical); "cpu" is the original path.
POSTPROCESS = os.environ.get("FACE_RESTORE_POSTPROCESS", "cuda")

app = FastAPI()


def _keep_frames_on_gpu(decoder):
    """The decoder's own chunk loop (inference/decoders/tiny.py), without the copy of every chunk to the CPU."""
    def decode_chunks(latents, lq_video, *, device, dtype, use_parallel, first=True):
        outputs = []
        for latent_start in range(0, latents.shape[2], 4):
            latent_stop = min(latent_start + 4, latents.shape[2])
            current_latents = latents[:, :, latent_start:latent_stop].to(device=device, dtype=dtype)
            if first and latent_start == 0:
                frame_start, frame_count = 0, 4 * (latent_stop - latent_start) - 3
            else:
                frame_start, frame_count = 4 * latent_start - (3 if first else 0), 4 * (latent_stop - latent_start)
            current_lq = lq_video[:, :, frame_start:frame_start + frame_count].to(device=device).to(dtype=dtype)
            current = decoder.module.decode_video(current_latents.transpose(1, 2), parallel=use_parallel,
                                                  show_progress_bar=False, cond=current_lq).transpose(1, 2)
            outputs.append(current.detach())
        return torch.cat(outputs, dim=2)
    decoder._decode_chunks = decode_chunks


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
        if POSTPROCESS == "cuda":
            if not hasattr(_pipeline.bundle.decoder, "_decode_chunks"):
                raise RuntimeError("FACE_RESTORE_POSTPROCESS=cuda needs the tiny decoder")
            _keep_frames_on_gpu(_pipeline.bundle.decoder)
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


def _restore(frames, size):
    """Restore uint8 (frames, 3, H, W) RGB to (frames, 3, size, size); returns frames and a report."""
    from inference.request import InferenceRequest
    if size % 128 or not 256 <= size <= 2048:
        raise HTTPException(400, "size must be a multiple of 128 between 256 and 2048")
    if frames.ndim != 4 or frames.shape[1] != 3 or frames.dtype != np.uint8:
        raise HTTPException(400, "expected uint8 frames shaped (frames, 3, H, W)")
    count = len(frames)
    clip = torch.from_numpy(frames).float().div(127.5).sub(1.0).permute(1, 0, 2, 3).unsqueeze(0)
    started = time.perf_counter()
    with _lock, torch.inference_mode():
        torch.cuda.reset_peak_memory_stats()
        result = pipeline().infer(InferenceRequest(lq_video=clip, height=size, width=size, fps=25.0),
                                  progress=lambda message: None)
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated()
    inferred = time.perf_counter()
    video = result.video
    if video is None:
        raise HTTPException(500, "model returned no frames")
    if video.ndim == 5:
        video = video[0]
    if video.shape[0] == 3 and video.shape[1] != 3:
        video = video.permute(1, 0, 2, 3)
    if POSTPROCESS == "cuda":
        video = video.to("cuda")
    out = video.float().add(1.0).mul(127.5).round().clamp(0, 255).byte().cpu().numpy()
    if len(out) < count:
        # The streaming model can end a few frames short; hold the last frame so
        # the caller's timeline is intact (it blends detail only, so this is benign).
        out = np.concatenate([out, np.repeat(out[-1:], count - len(out), axis=0)])
    out = np.ascontiguousarray(out[:count])
    seconds = time.perf_counter() - started
    return out, {"infer_seconds": inferred - started, "convert_seconds": time.perf_counter() - inferred,
                 "postprocess": POSTPROCESS, "frames": count, "model_frames": int(video.shape[0]), "size": size, "seconds": seconds,
                 "frames_per_second": count / seconds, "peak_torch_bytes": int(peak), "model": "flashvsr-plus",
                 "mode": MODE, "temporal_compression": TEMPORAL_COMPRESSION, "device": "cuda"}


@app.post("/restore")
def restore(req: RestoreRequest):
    source, target = _inside_jobs(req.input_path), _inside_jobs(req.output_path)
    out, report = _restore(np.load(source), req.size)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".partial.npy")
    np.save(temporary, out)
    os.replace(temporary, target)
    return report


@app.post("/restore-frames")
async def restore_frames(request: Request, frames: int, height: int, width: int, size: int = 1024):
    """The same restoration with the frames in the request and response bodies.

    Raw uint8 (frames, 3, H, W) in, raw uint8 (frames, 3, size, size) out, with the
    report in the X-Restore-Report header. Writing the restored clip to the job
    volume and reading it back took about as long as the restoration itself.
    """
    body = await request.body()
    if not 1 <= frames <= 2000 or len(body) != frames * 3 * height * width:
        raise HTTPException(400, "body must be frames*3*height*width bytes")
    clip = np.frombuffer(body, np.uint8).reshape(frames, 3, height, width)
    out, report = await run_in_threadpool(_restore, clip, size)
    return Response(content=memoryview(out).cast("B"), media_type="application/octet-stream",
                    headers={"X-Restore-Report": json.dumps(report)})
