import asyncio
from contextlib import asynccontextmanager
import os
from pathlib import Path
import threading
from typing import Literal
from fastapi import FastAPI,HTTPException
from pydantic import BaseModel,ConfigDict,Field,field_validator,model_validator
from .engine import Engine,POLICY,MODEL_REVISION,SOURCE_REVISION

_engine=None
_lock=threading.Lock()


@asynccontextmanager
async def lifespan(app):
    global _engine
    _engine=await asyncio.to_thread(Engine)
    yield


app=FastAPI(title='IndexTTS2.5 isolated CUDA quality trial',lifespan=lifespan)


class Request(BaseModel):
    model_config=ConfigDict(extra='forbid')
    text:str=Field(min_length=1,max_length=1500)
    language:Literal['en','es']
    reference_path:str
    output_path:str
    emotion_reference_path:str|None=None
    emotion_strength:float=Field(.6,ge=0,le=1,allow_inf_nan=False)
    emotion_vector:list[float]|None=Field(None,min_length=8,max_length=8)
    duration_factor:float=Field(1,ge=.5,le=2,allow_inf_nan=False)
    seed:int=Field(42,ge=0,le=2**31-1)

    @field_validator('text')
    @classmethod
    def plain(cls,value):
        if not value.strip() or '<|' in value or '|>' in value:raise ValueError('Use nonempty speech text')
        return value.strip()

    @model_validator(mode='after')
    def emotion(self):
        import math
        if self.emotion_vector is not None:
            if self.emotion_reference_path:raise ValueError('Use one emotion conditioning method')
            if any(not math.isfinite(v) or not 0<=v<=1 for v in self.emotion_vector):raise ValueError('Emotion values must be finite in [0,1]')
        return self


def checked(value,exists=True):
    root=Path(os.environ.get('JOB_ARTIFACTS_DIR','/jobs')).resolve();path=Path(value).resolve()
    if path==root or not path.is_relative_to(root):raise HTTPException(400,'Media must be inside jobs volume')
    if exists and not path.is_file():raise HTTPException(400,'Reference is unavailable')
    return path


@app.get('/ready')
@app.get('/health')
def ready():
    if _engine is None:raise HTTPException(503,'Index CUDA models are loading')
    return {'status':'ok','policy':POLICY,'source_revision':SOURCE_REVISION,'model_revision':MODEL_REVISION,
            'devices':_engine.audit(),'gpu':_engine.gpu,'gpu_uuid':_engine.gpu_uuid,'cpu_offload':False,'experimental':True}


@app.post('/synthesize')
def synthesize(req:Request):
    inputs=[checked(req.reference_path)]
    if req.emotion_reference_path:inputs.append(checked(req.emotion_reference_path))
    output=checked(req.output_path,False)
    if output in inputs or output.suffix!='.wav':raise HTTPException(400,'Use a separate WAV output')
    if _engine is None:raise HTTPException(503,'Index CUDA models are loading')
    try:
        with _lock:report=_engine.render(req)
        return {'status':'ok','output_path':str(output),'report':report}
    except ValueError as exc:raise HTTPException(422,str(exc)) from exc
    except Exception as exc:raise HTTPException(500,f'{type(exc).__name__}: {exc}') from exc
