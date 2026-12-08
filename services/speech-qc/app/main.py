"""Independent recognition and word alignment on CUDA. No expected-text prompt."""
import hashlib
import json
import os
from pathlib import Path
from threading import Lock
import time

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict

POLICY = "qwen3-speech-qc-v1"
ASR_REVISION = "7278e1e70fe206f11671096ffdd38061171dd6e5"
ALIGN_REVISION = "c7cbfc2048c462b0d63a45797104fc9db3ad62b7"
app = FastAPI()
lock = Lock()
model = None


class Request(BaseModel):
    model_config = ConfigDict(extra="forbid")
    audio_path: str
    language: str


class ActivityRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    audio_path: str
    start_seconds: float = 0
    end_seconds: float | None = None


@app.post("/activity")
def activity(request: ActivityRequest):
    from .activity import measure
    try:
        path = checked_path(request.audio_path)
        with lock:
            return measure(path, request.start_seconds, request.end_seconds)
    except (ValueError, OSError) as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/quality")
def quality(request: ActivityRequest):
    from .quality import measure
    try:
        path = checked_path(request.audio_path)
        with lock:
            return measure(path, request.start_seconds, request.end_seconds)
    except (ValueError, OSError) as exc:
        raise HTTPException(400, str(exc)) from exc


def checked_path(value):
    root = Path(os.environ.get("JOB_ARTIFACTS_DIR", "/jobs")).resolve()
    path = Path(value).resolve(strict=True)
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError("Audio must be a file inside the jobs volume")
    return path


def verify_snapshot(path, revision):
    manifest = json.loads((path / "verified-model.json").read_text())
    if manifest["revision"] != revision:
        raise RuntimeError("Unexpected speech QC model revision")
    for name, expected in manifest["sha256"].items():
        file = (path / name).resolve()
        if not file.is_relative_to(path.resolve()):
            raise RuntimeError("Invalid model manifest path")
        sha = hashlib.sha256()
        with file.open("rb") as stream:
            for block in iter(lambda: stream.read(8 << 20), b""):
                sha.update(block)
        if sha.hexdigest() != expected:
            raise RuntimeError(f"Speech QC model checksum failed: {name}")


def get_model():
    global model
    if model is not None:
        return model
    import torch
    from transformers import WhisperFeatureExtractor
    from qwen_asr import Qwen3ASRModel

    if not torch.cuda.is_available():
        raise RuntimeError("Speech QC requires CUDA; CPU fallback is disabled")

    class CudaFeatures(WhisperFeatureExtractor):
        def __call__(self, *args, **kwargs):
            kwargs["device"] = "cuda"
            return super().__call__(*args, **kwargs)

    asr_path = Path("/models/qwen3-asr-oct8")
    align_path = Path("/models/qwen3-align-oct8")
    verify_snapshot(asr_path, ASR_REVISION)
    verify_snapshot(align_path, ALIGN_REVISION)
    loaded = Qwen3ASRModel.from_pretrained(
        str(asr_path), dtype=torch.bfloat16, device_map="cuda:0",
        attn_implementation="sdpa", max_inference_batch_size=8, max_new_tokens=512,
        forced_aligner=str(align_path),
        forced_aligner_kwargs={"dtype": torch.bfloat16, "device_map": "cuda:0",
                               "attn_implementation": "sdpa"})
    for processor in (loaded.processor, loaded.forced_aligner.processor):
        feature = processor.feature_extractor
        if not isinstance(feature, WhisperFeatureExtractor):
            raise RuntimeError("Unsupported feature extractor; refusing CPU frontend")
        feature.__class__ = CudaFeatures
    for module in (loaded.model, loaded.forced_aligner.model):
        if any(p.device.type != "cuda" for p in module.parameters()):
            raise RuntimeError("Speech QC model offloaded from CUDA")
        module.eval()
    model = loaded
    return model


@app.get("/health")
def health():
    return {"status": "ready" if model is not None else "cold", "policy": POLICY}


@app.post("/warm")
def warm():
    with lock:
        get_model()
    return health()


# The recognizer's languages that the MOSS voice also speaks, and the ones among them
# the aligner can time word by word (the rest return text with no word times).
LANGUAGES = {"en": "English", "es": "Spanish", "fr": "French", "de": "German", "it": "Italian", "pt": "Portuguese",
             "zh": "Chinese", "yue": "Cantonese", "ja": "Japanese", "ko": "Korean", "ru": "Russian", "ar": "Arabic",
             "cs": "Czech", "da": "Danish", "nl": "Dutch", "fi": "Finnish", "el": "Greek", "hi": "Hindi",
             "hu": "Hungarian", "mk": "Macedonian", "ms": "Malay", "fa": "Persian", "pl": "Polish", "ro": "Romanian",
             "sv": "Swedish", "tl": "Filipino", "th": "Thai", "tr": "Turkish", "vi": "Vietnamese"}
ALIGNED = {"zh", "en", "yue", "fr", "de", "it", "ja", "ko", "pt", "ru", "es"}


@app.post("/recognize")
def recognize(request: Request):
    try:
        path = checked_path(request.audio_path)
        language = LANGUAGES[request.language]
        import soundfile as sf
        import torch
        import torchaudio.functional as audio_ops
        started = time.perf_counter()
        data, rate = sf.read(path, dtype="float32", always_2d=True)
        if not 0 < len(data) / rate <= 45:
            raise ValueError("Speech QC accepts nonempty utterances up to 45 seconds")
        with lock, torch.inference_mode():
            loaded = get_model()
            samples = torch.as_tensor(data, device="cuda").mean(-1)
            if not torch.isfinite(samples).all():
                raise ValueError("Nonfinite audio")
            if rate != 16000:
                samples = audio_ops.resample(samples, rate, 16000)
            metrics = {"clipping_fraction": float((samples.abs() >= .999).float().mean()),
                       "click_fraction": float((samples.diff().abs() > .5).float().mean()) if len(samples)>1 else 0.,
                       "duration_seconds": len(data)/rate}
            # The package accepts numpy audio; log-mel extraction is routed to CUDA above.
            result = loaded.transcribe(audio=(samples.cpu().numpy(), 16000),
                                       context="", language=language, return_time_stamps=request.language in ALIGNED)[0]
            words = [{"text": item.text, "start": float(item.start_time), "end": float(item.end_time)}
                     for item in (result.time_stamps.items if result.time_stamps is not None else [])]
        return {"policy": POLICY, "text": result.text, "language": result.language,
                "words": words, "audio_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "asr_revision": ASR_REVISION, "align_revision": ALIGN_REVISION,
                "devices": {"asr": "cuda", "aligner": "cuda", "log_mel": "cuda", "resampler": "cuda"},
                "audio_metrics": metrics, "cpu_offload": False, "seconds": round(time.perf_counter() - started, 3)}
    except (ValueError, KeyError, FileNotFoundError) as exc:
        raise HTTPException(400, str(exc)) from exc
