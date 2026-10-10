"""Private shared-volume CUDA voice service. No silent backend fallback."""
import asyncio
from contextlib import asynccontextmanager
import os
from pathlib import Path
import threading
from typing import Literal
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from .engine import Engine, POLICY, MODEL_REVISION, LANGUAGES
from .languages import APPROVED

_engine = None
_lock = threading.Lock()

@asynccontextmanager
async def lifespan(app):
    global _engine
    _engine = await asyncio.to_thread(Engine)
    yield

app = FastAPI(title='MOSS-TTS v1.5 CUDA', lifespan=lifespan)

class Pause(BaseModel):
    model_config = ConfigDict(extra='forbid')
    after_word: int = Field(ge=1)
    seconds: float = Field(ge=.05,le=.5,allow_inf_nan=False)


class Request(BaseModel):
    model_config = ConfigDict(extra='forbid')
    text: str = Field(min_length=1, max_length=5000)
    language: str
    reference_path: str
    output_path: str
    target_seconds: float | None = Field(None, ge=.4, le=35)
    style: Literal['neutral', 'conversational'] = 'neutral'
    seed: int = Field(42, ge=0, le=2**31-1)
    mode: Literal['generation','continuation'] = 'generation'
    reference_text: str = Field('',max_length=1000)
    phonemes: dict[str,str] = Field(default_factory=dict,max_length=30)
    pauses: list[Pause] = Field(default_factory=list,max_length=12)
    decoding_profile: Literal['baseline','controlled','steady'] = 'baseline'

    @field_validator('phonemes')
    @classmethod
    def phoneme_hints(cls,value):
        if any(not k.strip() or not v.strip() or max(len(k),len(v))>100
               or any(c in k+v for c in '<>[]{}\n/') for k,v in value.items()):
            raise ValueError('Use bounded plain IPA hints')
        if len({k.casefold() for k in value})!=len(value):raise ValueError('Duplicate IPA keys')
        return value

    @field_validator('text','reference_text')
    @classmethod
    def plain_text(cls, value, info):
        if (info.field_name=='text' and not value.strip()) or '<|' in value or '|>' in value or '[pause' in value:
            raise ValueError('Provide plain nonempty speech text')
        return value.strip()

    @model_validator(mode='after')
    def controls_valid(self):
        from .controls import conditioned_text
        conditioned_text(self.text,self.phonemes,self.pauses)
        if self.mode=='continuation' and not self.reference_text:
            raise ValueError('Continuation requires the reference transcript')
        return self

    @field_validator('language')
    @classmethod
    def supported(cls, value):
        if value not in LANGUAGES:
            raise ValueError('Unsupported MOSS language')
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
            'devices':_engine.audit(), 'gpu':_engine.gpu, 'gpu_uuid':getattr(_engine,'gpu_uuid',None), 'cpu_offload':False,
            'languages':list(LANGUAGES), 'experimental_languages':sorted(set(LANGUAGES)-set(APPROVED))}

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
