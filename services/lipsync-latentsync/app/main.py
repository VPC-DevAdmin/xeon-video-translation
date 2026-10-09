"""LatentSync lipsync microservice.

Endpoints:
- GET  /health         — liveness + top-level readiness summary
- GET  /ready          — imports the ML stack; reports which deps are live.
- GET  /weights        — reports which weight files are present on disk.
- POST /lipsync        — run lipsync. Returns 501 through PR-LS-1b; flips
                         on in PR-LS-1c.

Input paths live under /jobs (shared volume). No bytes cross the wire.

Staging:

  PR-LS-1a (shipped)  HTTP scaffold, /lipsync returns structured 501
  PR-LS-1b (current)  ML deps installed + weight download live. Once the
                      user runs `make models-latentsync`, /ready and
                      /weights both turn green. /lipsync still 501.
  PR-LS-1c            First runnable inference. Expect ~10 min/sec of
                      source video on CPU — batch workflow territory.

CPU realism: LatentSync is SD 1.5 latent diffusion per frame. Even with
every CPU optimization we have, a 10-second clip will take ~1.5–2 hours.
This service is designed for **batch workflows**, not live demos. Budget
accordingly.
"""

from __future__ import annotations

import importlib
import logging
import os
import threading
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s :: %(message)s",
)
log = logging.getLogger(__name__)

VERSION = "0.3.0"
# Flipped True in PR-LS-1c. /lipsync now dispatches to the real
# LatentSync pipeline under app/latentsync_driver/inference.py.
INFERENCE_IMPLEMENTED = True
_INFERENCE_LOCK = threading.RLock()
# Phase string surfaced in /health so operators can tell at a glance
# which staged PR built the image they're poking at.
PHASE = "PR-LS-1c (inference live)"

MODEL_CACHE_DIR = Path(os.environ.get("MODEL_CACHE_DIR", "/models"))
WEIGHTS_ROOT = MODEL_CACHE_DIR / "latentsync"


app = FastAPI(
    title="polyglot-demo lipsync (LatentSync)",
    version=VERSION,
    description=(
        "CPU LatentSync lipsync service. "
        f"{PHASE}. Budget ~10 min of wall-clock per second of source video. "
        "Set LATENTSYNC_DRY_RUN=1 for fast wiring smoke tests."
    ),
)


_WARMUP_STATE: dict = {"status": "disabled"}


@app.on_event("startup")
def _log_startup() -> None:
    log.info(
        "lipsync-latentsync %s starting — inference_implemented=%s",
        VERSION, INFERENCE_IMPLEMENTED,
    )
    if os.environ.get("LATENTSYNC_WARMUP", "0") == "1":
        _WARMUP_STATE["status"] = "running"

        def _warm():
            try:
                from .latentsync_driver.inference import WeightPaths, warmup

                weight_paths = WeightPaths.from_cache(MODEL_CACHE_DIR)
                if weight_paths.missing():
                    _WARMUP_STATE.update(status="skipped", reason="weights missing")
                    return
                seconds = warmup(weight_paths)
                _WARMUP_STATE.update(status="done", seconds=round(seconds, 1))
                log.info("warm-up complete in %.1fs (pipeline, pool, detector sessions)", seconds)
            except Exception as exc:  # the first request will retry and surface the error
                _WARMUP_STATE.update(status="failed", error=f"{type(exc).__name__}: {exc}")
                log.exception("warm-up failed")

        threading.Thread(target=_warm, name="latentsync-warmup", daemon=True).start()


# --------------------------------------------------------------------------- #
# Request / response models
#
# The shape matches lipsync-musetalk's request so the backend can hand
# either service the same payload. Per-request quality knobs for LatentSync
# (denoising step count, CFG scale, guidance, ...) land in PR-LS-1c; they
# live as optional fields here so future requests are forward-compatible.
# --------------------------------------------------------------------------- #


class LipsyncRequest(BaseModel):
    preserve_texture: bool = False
    output_start_frame: int = Field(0, ge=0)
    output_end_frame: int | None = Field(None, ge=1)
    video_path: str = Field(
        ..., description="Absolute path to the source video (shared /jobs volume).",
    )
    audio_path: str = Field(
        ..., description="Absolute path to the new audio.",
    )
    output_path: str = Field(
        ..., description="Where to write the lipsynced MP4.",
    )

    # Per-request quality knobs. Forward-compat placeholders today; wired
    # up in PR-LS-1c when inference lands. Omit to use service env defaults.
    num_inference_steps: int | None = Field(
        None, ge=1, le=100,
        description=(
            "Number of latent-diffusion steps per frame. More steps usually improve detail "
            "and take longer; pose and identity errors may persist. LatentSync default is 20; 10 is a "
            "common 'draft' setting. Omit to use LATENTSYNC_STEPS env."
        ),
    )
    guidance_scale: float | None = Field(
        None, ge=0.0, le=15.0,
        description=(
            "Classifier-free guidance scale. Default 1.5 in LatentSync; "
            "higher pushes mouth shapes harder at the cost of identity "
            "drift. Omit to use LATENTSYNC_GUIDANCE env."
        ),
    )
    seed: int | None = Field(
        None,
        description="Diffusion seed for reproducibility. Omit for random.",
    )
    # Shared face track across render windows (see latentsync_driver/face_track.py).
    face_track_source: str | None = Field(
        None,
        description=(
            "Full source clip this video_path was cut from (shared /jobs volume). "
            "Its landmark track is built once per content hash and sliced per window."
        ),
    )
    face_track_offset_frames: int | None = Field(
        None, ge=0,
        description="First frame of this window on the source's 25 fps grid.",
    )
    face_track_identity: int | None = Field(
        None, ge=0, le=15,
        description=(
            "Render on this person's face track (POST /faces/identities numbers "
            "the people in face_track_source left to right). Omit for the largest face."
        ),
    )
    persona_key: str | None = Field(
        None, max_length=128, pattern=r"^[A-Za-z0-9._-]+$",
        description=(
            "Stable name for a fixed persona clip. Workers keep that clip's "
            "audio-independent conditioning resident so repeated replies skip "
            "the per-chunk VAE encodes."
        ),
    )


class PrepareRequest(BaseModel):
    video_path: str
    audio_path: str
    face_track_source: str | None = None
    face_track_offset_frames: int | None = Field(None, ge=0)
    face_track_identity: int | None = Field(None, ge=0, le=15)


class IdentitiesRequest(BaseModel):
    video_path: str


class LipsyncResponse(BaseModel):
    status: Literal["ok", "not_implemented"]
    output_path: str | None = None
    frames_processed: int | None = None
    duration_ms: int | None = None
    detail: str | None = None


# --------------------------------------------------------------------------- #
# Readiness introspection
#
# Python modules the inference code will need. PR-LS-1a shipped no ML
# stack so every import failed; PR-LS-1b (this PR) should have them all
# importable. If /ready still shows failures after a clean rebuild,
# that's a Dockerfile or pyproject problem, not a code problem.
# --------------------------------------------------------------------------- #


_REQUIRED_MODULES = (
    "torch",
    "torchvision",
    "diffusers",
    "transformers",
    "accelerate",
    "einops",
    "omegaconf",
    "librosa",
    "soundfile",
    "decord",
    "cv2",
    "mediapipe",
    "insightface",
    "onnxruntime",
    "huggingface_hub",
    # LatentSync uses the original openai/whisper package (loads
    # whisper/tiny.pt directly), not transformers.WhisperModel.
    "whisper",
    "imageio",
    "scenedetect",
    "kornia",
    "face_alignment",
)

# CPU-only accelerators. On CUDA the UNet runs fp16 on the native kernels,
# sharded across GPUs; IPEX and DeepCache are not installed in the GPU
# image and must not make /ready report "degraded" there.
_CPU_ONLY_MODULES = ("intel_extension_for_pytorch", "DeepCache")


def _required_modules() -> tuple[str, ...]:
    if os.environ.get("DEVICE", "cpu").lower().startswith("cuda"):
        return _REQUIRED_MODULES
    return _REQUIRED_MODULES + _CPU_ONLY_MODULES


def _dep_status() -> dict[str, dict]:
    status: dict[str, dict] = {}
    for name in _required_modules():
        try:
            mod = importlib.import_module(name)
        except Exception as e:
            status[name] = {"ok": False, "error": f"{type(e).__name__}: {e}"}
            continue
        version = getattr(mod, "__version__", None)
        status[name] = {"ok": True, "version": version}
    return status


# Each entry: (relative path under /models/latentsync, minimum plausible
# size). The manifest was realigned in PR-LS-1b against the actual layout
# published at https://huggingface.co/ByteDance/LatentSync-1.6 — upstream
# README's "if the download is successful, the checkpoints should appear
# as follows" section.
#
# Sizes are defensive lower bounds so we catch truncated downloads
# without becoming brittle across minor release size drift.
_REQUIRED_WEIGHTS: tuple[tuple[str, int], ...] = (
    # Main diffusion UNet. SD 1.5 at heart, fine-tuned for lipsync.
    # Current release is ~5 GB at float32.
    ("latentsync_unet.pt",       4_000_000_000),
    # SyncNet auxiliary model, used for audio-visual supervision. Loaded
    # separately from the UNet. Current release is ~1.6 GB.
    ("stable_syncnet.pt",        1_000_000_000),
    # OpenAI Whisper tiny, bundled inside the LatentSync repo. Loaded
    # through the openai-whisper package, not transformers.
    ("whisper/tiny.pt",             50_000_000),
)


def _weight_status() -> dict[str, dict]:
    status: dict[str, dict] = {}
    for rel, min_bytes in _REQUIRED_WEIGHTS:
        path = WEIGHTS_ROOT / rel
        if not path.exists():
            status[rel] = {"ok": False, "reason": "missing"}
            continue
        size = path.stat().st_size
        if size < min_bytes:
            status[rel] = {
                "ok": False,
                "reason": f"truncated? {size} < expected {min_bytes}",
                "size_bytes": size,
            }
            continue
        status[rel] = {"ok": True, "size_bytes": size}
    return status


# --------------------------------------------------------------------------- #
# Endpoints
# --------------------------------------------------------------------------- #


@app.get("/health")
def health() -> dict:
    weights = _weight_status()
    all_weights_present = all(w["ok"] for w in weights.values())
    return {
        "status": "ok",
        "service": "lipsync-latentsync",
        "version": VERSION,
        "inference_implemented": INFERENCE_IMPLEMENTED,
        "weights_ready": all_weights_present,
        "phase": PHASE,
        "milestone": (
            "LatentSync inference is live on CPU. Budget ~10 min wall-clock "
            "per second of source video (SD 1.5 latent diffusion per frame). "
            "Set LATENTSYNC_DRY_RUN=1 for a 1-step smoke test of the wiring."
        ),
        "latentsync_repo": os.environ.get(
            "LATENTSYNC_HF_REPO", "ByteDance/LatentSync-1.6",
        ),
        "num_inference_steps": os.environ.get("LATENTSYNC_STEPS", "20"),
        "guidance_scale": os.environ.get("LATENTSYNC_GUIDANCE", "1.5"),
        "dry_run_default": os.environ.get("LATENTSYNC_DRY_RUN", "0"),
        # Performance knobs surfaced for debugging: operators can curl
        # /health to confirm the container is running the configuration
        # they intended without having to docker exec and grep env.
        "device": os.environ.get("DEVICE", "cpu"),
        "dtype": os.environ.get("LATENTSYNC_DTYPE")
        or os.environ.get("LATENTSYNC_IPEX_DTYPE", "fp16 on cuda / fp32 on cpu"),
        "shard_mode": os.environ.get("LATENTSYNC_SHARD_MODE", "process"),
        "warmup": _WARMUP_STATE,
        "video_encoder": os.environ.get("LATENTSYNC_VIDEO_ENCODER", "h264_nvenc on cuda / libx264 on cpu"),
        # CPU-only accelerators; reported so a CPU operator can confirm them.
        "ipex_dtype": os.environ.get("LATENTSYNC_IPEX_DTYPE", "fp32"),
        "deepcache_enabled": os.environ.get("LATENTSYNC_ENABLE_DEEPCACHE", "1"),
        "ld_preload": os.environ.get("LD_PRELOAD", ""),
    }


@app.get("/ready")
def ready() -> dict:
    from gpu_runtime import capabilities
    runtime = capabilities()
    deps = _dep_status()
    missing = [name for name, info in deps.items() if not info["ok"]]
    return {
        "status": "ok" if not missing and runtime["ready"] else "degraded",
        "runtime": runtime,
        "deps": deps,
        "missing_or_broken": missing,
        "note": (
            "All listed modules should import cleanly after PR-LS-1b's "
            "image build. Any `ok=false` here means a Dockerfile or "
            "pyproject.toml regression — check `docker compose logs "
            "lipsync-latentsync` and `make rebuild`."
        ),
    }


@app.get("/weights")
def weights() -> dict:
    w = _weight_status()
    missing = [rel for rel, info in w.items() if not info["ok"]]
    return {
        "status": "ok" if not missing else "incomplete",
        "cache_dir": str(WEIGHTS_ROOT),
        "weights": w,
        "missing_or_truncated": missing,
        "download_command": (
            "docker compose exec lipsync-latentsync "
            "bash /app/scripts/download_models.sh"
        ),
        "note": (
            "Run `make models-latentsync` (or the download_command above) "
            "to pull the ~6.6 GB of weights into the shared /models volume. "
            "First pull takes a few minutes on a decent connection; "
            "subsequent container restarts reuse the volume."
        ),
    }


@app.post("/lipsync/prepare")
def lipsync_prepare(req: PrepareRequest) -> dict:
    """Prepare a window (decode, warp, audio features) ahead of its /lipsync
    call. Does not take the inference lock, so it overlaps the window that is
    denoising. Best effort: a failure here only means the later /lipsync
    computes the inputs itself."""
    import time

    root = Path(os.environ.get("JOB_ARTIFACTS_DIR", "/jobs")).resolve()
    for value in (req.video_path, req.audio_path, req.face_track_source):
        if value is None:
            continue
        candidate = Path(value).resolve()
        if not candidate.is_relative_to(root) or candidate == root:
            raise HTTPException(400, "media paths must be inside JOB_ARTIFACTS_DIR")
        if not candidate.exists():
            raise HTTPException(400, f"not visible to this service: {value}")
    from .latentsync_driver.inference import WeightPaths, prepare

    weight_paths = WeightPaths.from_cache(MODEL_CACHE_DIR)
    if weight_paths.missing():
        raise HTTPException(503, {"phase": "weights-missing"})
    started = time.perf_counter()
    try:
        result = prepare(
            req.video_path, req.audio_path, weight_paths,
            face_track_source=req.face_track_source,
            face_track_offset_frames=req.face_track_offset_frames or 0,
            face_track_identity=req.face_track_identity,
        )
    except Exception as e:
        log.exception("prepare failed")
        raise HTTPException(500, {"phase": "prepare", "error": f"{type(e).__name__}: {e}"})
    return {"status": "ok", **result, "duration_ms": int((time.perf_counter() - started) * 1000)}


@app.post("/faces/identities")
def faces_identities(req: IdentitiesRequest) -> dict:
    """The people in a clip: presence, mean position and per-frame mouth opening
    on the 25 fps grid. Builds the per-person face tracks (cached by content)
    that /lipsync uses with face_track_identity. Takes the inference lock: on a
    long clip this is minutes of detection."""
    root = Path(os.environ.get("JOB_ARTIFACTS_DIR", "/jobs")).resolve()
    candidate = Path(req.video_path).resolve()
    if not candidate.is_relative_to(root) or candidate == root:
        raise HTTPException(400, "media paths must be inside JOB_ARTIFACTS_DIR")
    if not candidate.exists():
        raise HTTPException(400, f"not visible to this service: {req.video_path}")
    from .latentsync_driver.inference import WeightPaths, identities

    weight_paths = WeightPaths.from_cache(MODEL_CACHE_DIR)
    if weight_paths.missing():
        raise HTTPException(503, {"phase": "weights-missing"})
    try:
        with _INFERENCE_LOCK:
            return {"status": "ok", **identities(candidate, weight_paths)}
    except FileNotFoundError as e:
        raise HTTPException(503, {"phase": "identities", "error": str(e)})
    except Exception as e:
        log.exception("identities failed")
        raise HTTPException(500, {"phase": "identities", "error": f"{type(e).__name__}: {e}"})


@app.post("/lipsync", response_model=LipsyncResponse)
def lipsync(req: LipsyncRequest) -> LipsyncResponse:
    from gpu_runtime import span
    with _INFERENCE_LOCK, span("renderer.lipsync", service=app.title):
        return _lipsync_locked(req)


def _lipsync_locked(req: LipsyncRequest) -> LipsyncResponse:
    """Run LatentSync inference end-to-end.

    Error translation mirrors lipsync-musetalk's conventions so the
    backend client can treat both services uniformly:

      400  caller-side: video/audio file not visible to this service
      422  input rejected mid-inference (no face detected, etc.)
      500  unexpected crash; see service logs
      503  weights not on disk — operator needs to run
           `make models-latentsync`
    """
    import time

    root = Path(os.environ.get("JOB_ARTIFACTS_DIR", "/jobs")).resolve()
    for value in (req.video_path, req.audio_path, req.output_path, req.face_track_source):
        if value is None:
            continue
        candidate = Path(value).resolve()
        if not candidate.is_relative_to(root) or candidate == root:
            raise HTTPException(400, "media paths must be inside JOB_ARTIFACTS_DIR")
    if req.face_track_source and not Path(req.face_track_source).exists():
        raise HTTPException(400, f"face_track_source not visible: {req.face_track_source}")
    video = Path(req.video_path)
    audio = Path(req.audio_path)

    if not video.exists():
        raise HTTPException(
            status_code=400,
            detail=(
                f"video_path not visible to this service: {video!s}. "
                "Both services must mount the same /jobs volume."
            ),
        )
    if not audio.exists():
        raise HTTPException(
            status_code=400,
            detail=f"audio_path not visible: {audio!s}.",
        )

    # Imported here (not at module top) so /health and /ready stay
    # responsive even if torch/diffusers can't load. The first real
    # request pays the ~1–2 s import cost.
    from .latentsync_driver.inference import WeightPaths, run

    weight_paths = WeightPaths.from_cache(MODEL_CACHE_DIR)
    if weight_paths.missing():
        raise HTTPException(
            status_code=503,
            detail={
                "phase": "weights-missing",
                "missing": [str(p) for p in weight_paths.missing()],
                "fix": (
                    "docker compose exec lipsync-latentsync "
                    "bash /app/scripts/download_models.sh"
                ),
            },
        )

    started = time.perf_counter()
    try:
        result = run(
            video_path=video,
            audio_path=audio,
            output_path=Path(req.output_path),
            weight_paths=weight_paths,
            num_inference_steps=req.num_inference_steps,
            guidance_scale=req.guidance_scale,
            seed=req.seed,
            face_track_source=req.face_track_source,
            face_track_offset_frames=req.face_track_offset_frames or 0,
            face_track_identity=req.face_track_identity,
            persona_key=req.persona_key,
            preserve_texture=req.preserve_texture,
            output_start_frame=req.output_start_frame,
            output_end_frame=req.output_end_frame,
        )
    except FileNotFoundError as e:
        # Raised by the driver when an expected weight/config isn't on
        # disk. 503 so the backend client treats it as "operator needs
        # to run the download script", not "pipeline crashed".
        raise HTTPException(status_code=503, detail={"phase": "weights-missing", "error": str(e)})
    except RuntimeError as e:
        # Input-level problem (no face detected, unreadable video, ...).
        # 422 keeps these distinct from the 500s that mean "we broke".
        raise HTTPException(status_code=422, detail={"phase": "input-rejected", "error": str(e)})
    except Exception as e:
        log.exception("LatentSync inference failed")
        raise HTTPException(
            status_code=500,
            detail={"phase": "inference-error", "error": f"{type(e).__name__}: {e}"},
        )
    duration_ms = int((time.perf_counter() - started) * 1000)
    log.info(
        "lipsync done in %d ms — steps=%d guidance=%.2f dry_run=%s",
        duration_ms, result.num_inference_steps, result.guidance_scale, result.dry_run,
    )
    return LipsyncResponse(
        status="ok",
        output_path=result.output_path,
        frames_processed=result.frames_processed,
        duration_ms=duration_ms,
        detail=(
            f"num_inference_steps={result.num_inference_steps} "
            f"guidance_scale={result.guidance_scale:.2f} "
            f"dry_run={result.dry_run}"
        ),
    )


@app.on_event("shutdown")
def stop_workers():
    from .latentsync_driver.inference import shutdown_workers
    with _INFERENCE_LOCK:
        shutdown_workers()
