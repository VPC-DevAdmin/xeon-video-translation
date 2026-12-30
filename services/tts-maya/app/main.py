"""Private shared-volume CUDA voice service for Indian languages. No silent backend fallback."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
import os
from pathlib import Path
from typing import Literal
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, field_validator
from .engine import Engine, LANGUAGES, POLICY

_engine = None
_pool = ThreadPoolExecutor(max_workers=8)


@asynccontextmanager
async def lifespan(app):
    global _engine
    _engine = await asyncio.to_thread(Engine)
    yield

app = FastAPI(title='maya2-native CUDA', lifespan=lifespan)


class Line(BaseModel):
    model_config = ConfigDict(extra='forbid')
    text: str = Field(min_length=1, max_length=5000)
    language: str
    reference_path: str
    # The model clones from a short clip and its exact transcript.
    reference_text: str = Field(min_length=1, max_length=1000)
    reference_language: str = 'en'
    # How the reference shapes the take (see Engine._voice). 'primed' needs the three fields below.
    conditioning: Literal['clone', 'voiceprint', 'primed'] = 'clone'
    prime_path: str | None = None
    prime_text: str | None = Field(None, min_length=1, max_length=1000)
    prime_language: str | None = None

    @field_validator('text', 'reference_text')
    @classmethod
    def plain_text(cls, value):
        if not value.strip() or '<|' in value or '|>' in value:
            raise ValueError('Provide plain nonempty text')
        return value.strip()

    @field_validator('language', 'reference_language')
    @classmethod
    def supported(cls, value):
        if value not in LANGUAGES:
            raise ValueError('Unsupported maya2 language')
        return value


class Request(Line):
    output_path: str
    seed: int = Field(42, ge=0, le=2**31-1)


class Take(BaseModel):
    model_config = ConfigDict(extra='forbid')
    seed: int = Field(ge=0, le=2**31-1)
    output_path: str


class BatchRequest(Line):
    """Takes of one line that differ only in their seed, generated together."""
    takes: list[Take] = Field(min_length=1, max_length=8)


def checked(value, exists=True):
    root = Path(os.environ.get('JOB_ARTIFACTS_DIR', '/jobs')).resolve()
    path = Path(value).resolve()
    if path == root or not path.is_relative_to(root):
        raise HTTPException(400, 'Media paths must be inside JOB_ARTIFACTS_DIR')
    if exists and not path.is_file():
        raise HTTPException(400, 'Reference is unavailable')
    return path


def _render(req, takes):
    reference = checked(req.reference_path)
    primed = req.conditioning == 'primed'
    if primed and (not req.prime_path or not req.prime_text or req.prime_language not in LANGUAGES):
        raise HTTPException(400, 'A primed take needs prime_path, prime_text and a supported prime_language')
    prime = checked(req.prime_path) if primed else None
    outputs = [checked(path, False) for _, path in takes]
    if reference in outputs or len(set(outputs)) != len(outputs) or any(path.suffix != '.wav' for path in outputs):
        raise HTTPException(400, 'Use separate WAV output paths')
    if _engine is None:
        raise HTTPException(503, 'CUDA models are loading')
    def one(seed, output):
        return _engine.render(text=req.text, language=req.language, reference=reference,
                              reference_text=req.reference_text, reference_language=req.reference_language,
                              output=output, seed=seed, conditioning=req.conditioning, prime=prime,
                              prime_text=req.prime_text, prime_language=req.prime_language)
    try:
        return outputs, list(_pool.map(one, [seed for seed, _ in takes], outputs))
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except Exception as exc:
        raise HTTPException(500, f'{type(exc).__name__}: {exc}') from exc


@app.get('/ready')
@app.get('/health')
def ready():
    if _engine is None:
        raise HTTPException(503, 'CUDA models are loading')
    return {'status': 'ok', 'policy': POLICY, 'model_revision': _engine.revision, 'gpu': _engine.gpu,
            'languages': sorted(LANGUAGES), 'cpu_offload': False}


@app.post('/synthesize')
def synthesize(req: Request):
    outputs, reports = _render(req, [(req.seed, req.output_path)])
    return {'status': 'ok', 'output_path': str(outputs[0]), 'report': reports[0]}


@app.post('/synthesize-batch')
def synthesize_batch(req: BatchRequest):
    outputs, reports = _render(req, [(take.seed, take.output_path) for take in req.takes])
    return {'status': 'ok', 'output_paths': [str(path) for path in outputs], 'reports': reports}
