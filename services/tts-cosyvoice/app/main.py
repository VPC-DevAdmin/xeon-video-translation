"""Private shared-volume CUDA voice service. No silent backend fallback."""
import asyncio
from contextlib import asynccontextmanager
import os
from pathlib import Path
import threading
from typing import Literal
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, field_validator
from .engine import Engine, POLICY, MODEL_REVISION, LANGUAGES

_engine = None
_lock = threading.Lock()

@asynccontextmanager
async def lifespan(app):
    global _engine
    _engine = await asyncio.to_thread(Engine)
    yield

app = FastAPI(title='CosyVoice3 RL CUDA', lifespan=lifespan)

class Request(BaseModel):
    model_config = ConfigDict(extra='forbid')
    text: str = Field(min_length=1, max_length=5000)
    language: str
    reference_path: str
    output_path: str
    conditioning: Literal['cross_lingual', 'in_context'] = 'cross_lingual'
    reference_text: str = Field('', max_length=2000)
    style: Literal['neutral', 'conversational'] = 'neutral'
    seed: int = Field(42, ge=0, le=2**31-1)
    speed: float = Field(1., ge=.9, le=1.15)

    @field_validator('text')
    @classmethod
    def plain_text(cls, value):
        if not value.strip() or '<|' in value or '|>' in value:
            raise ValueError('Provide plain nonempty speech text')
        return value.strip()

    @field_validator('reference_text')
    @classmethod
    def plain_reference(cls, value):
        if '<|' in value or '|>' in value:
            raise ValueError('Reference transcript must be plain text')
        return value.strip()

    @field_validator('language')
    @classmethod
    def supported(cls, value):
        if value not in LANGUAGES:
            raise ValueError('Unsupported CosyVoice3 language')
        return value


def checked(value, exists=True):
    root = Path(os.environ.get('JOB_ARTIFACTS_DIR', '/jobs')).resolve()
    path = Path(value).resolve()
    if path == root or not path.is_relative_to(root):
        raise HTTPException(400, 'Media paths must be inside JOB_ARTIFACTS_DIR')
    if exists and not path.is_file():
        raise HTTPException(400, 'Reference is unavailable')
    return path

@app.get('/ready')
@app.get('/health')
def ready():
    if _engine is None:
        raise HTTPException(503, 'CUDA models are loading')
    return {'status':'ok', 'policy':POLICY, 'model_revision':MODEL_REVISION,
            'devices':_engine.audit(), 'gpu':_engine.gpu, 'cpu_offload':False}

@app.post('/synthesize')
def synthesize(req: Request):
    reference, output = checked(req.reference_path), checked(req.output_path, False)
    if output == reference or output.suffix != '.wav':
        raise HTTPException(400, 'Use a separate WAV output path')
    if _engine is None:
        raise HTTPException(503, 'CUDA models are loading')
    try:
        with _lock:
            report = _engine.render(req)
        return {'status':'ok', 'output_path':str(output), 'report':report}
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except Exception as exc:
        raise HTTPException(500, f'{type(exc).__name__}: {exc}') from exc
