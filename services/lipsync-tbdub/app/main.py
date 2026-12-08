"""Internal TBDub GPU service. One warm model per service/GPU, serialized inference."""
import asyncio
from contextlib import asynccontextmanager
import os
from pathlib import Path
import threading
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, ConfigDict
from .engine import Engine, POLICY, SOURCE_REVISION, CHECKPOINT_SHA256, VARIANT, STEPS, COMPILED

_engine=None
_lock=threading.Lock()


@asynccontextmanager
async def lifespan(app):
    global _engine
    _engine=await asyncio.to_thread(Engine)
    yield


app=FastAPI(title='TBDub CUDA renderer',lifespan=lifespan)


class RenderRequest(BaseModel):
    model_config=ConfigDict(extra='forbid')
    video_path:str
    audio_path:str
    output_path:str
    face_track_source:str|None=None
    face_track_offset_frames:int=Field(0,ge=0)
    # Frames of the face track (the whole speech span) on which to decide how the render is pasted.
    paste_decision_offset_frames:int|None=Field(None,ge=0)
    paste_decision_frames:int|None=Field(None,ge=1)
    face_track_identity:int|None=Field(None,ge=0,le=15)
    output_start_frame:int=Field(0,ge=0)
    output_end_frame:int|None=Field(None,gt=0)
    seed:int=Field(42,ge=0,le=2**31-1)
    fade_in_frames:int=Field(0,ge=0,le=25)  # ease from the original face into the render
    head_frames:int=Field(0,ge=0,le=38)     # export this many frames at the start of the core as <output>.head.mp4
    trail_frames:int=Field(0,ge=0,le=38)    # also export this many frames past the core, for a cross-fade into the next window
    verify_pixels:bool=False  # Internal acceptance replay; no effect on sampling.


def checked_path(value, exists=True):
    root=Path(os.environ.get('JOB_ARTIFACTS_DIR','/jobs')).resolve()
    path=Path(value).resolve()
    if path==root or not path.is_relative_to(root): raise HTTPException(400,'Media paths must be inside JOB_ARTIFACTS_DIR')
    if exists and not path.is_file(): raise HTTPException(400,'Input file is unavailable')
    return path


@app.get('/health')
@app.get('/ready')
def ready():
    if _engine is None: raise HTTPException(503,'GPU models are still loading')
    return {'status':'ok','policy':POLICY,'source_revision':SOURCE_REVISION,'checkpoint_sha256':CHECKPOINT_SHA256,
            'variant':VARIANT,'steps':STEPS,'compiled':COMPILED,'gpu':_engine.gpu,'cpu_offload':False,'load_seconds':_engine.load_seconds,
            'conditioning_cache':_engine.conditioning.audit(),
            'encoder':os.environ.get('TBDUB_ENCODER','legacy')}


@app.post('/lipsync')
def render(req:RenderRequest):
    inputs=[checked_path(req.video_path),checked_path(req.audio_path)]
    if req.face_track_source: inputs.append(checked_path(req.face_track_source))
    output=checked_path(req.output_path,exists=False)
    if output in inputs or output.suffix!='.mp4': raise HTTPException(400,'Use a separate MP4 output path')
    if _engine is None: raise HTTPException(503,'GPU models are still loading')
    try:
        with _lock: report=_engine.render(req)
        return {'status':'ok','output_path':str(output),'report':report}
    except ValueError as exc: raise HTTPException(422,str(exc)) from exc
    except Exception as exc: raise HTTPException(500,f'{type(exc).__name__}: {exc}') from exc


class PatchRequest(BaseModel):
    model_config=ConfigDict(extra='forbid')
    video_path:str
    patch_path:str
    output_path:str
    roi:tuple[int,int,int]
    primary_roi:tuple[int,int,int]|None=None
    start_frame:int=Field(0,ge=0)
    patch_start_frame:int=Field(0,ge=0)
    frames:int=Field(ge=1,le=38)
    fade:bool=True  # False: show the patch at full strength throughout (the video ends on it)
    blend_mouth:bool=False  # True: the mouth fades with the skin instead of switching whole (a join in a pause)
    blend_frames:int|None=Field(None,ge=2,le=38)  # fade over this many frames, placed where the two mouths agree best within `frames`


@app.post('/face-tail')
def face_tail(req:PatchRequest):
    inputs=[checked_path(req.video_path),checked_path(req.patch_path)]
    output=checked_path(req.output_path,exists=False)
    if output in inputs or output.suffix!='.mp4':
        raise HTTPException(400,'Use a separate MP4 output path')
    if _engine is None:
        raise HTTPException(503,'GPU service is still loading')
    from .patch import apply_patch
    try:
        with _lock:
            report=apply_patch(req)
        return {'status':'ok','output_path':str(output),'report':report}
    except ValueError as exc:
        raise HTTPException(422,str(exc)) from exc
    except Exception as exc:
        raise HTTPException(500,f'{type(exc).__name__}: {exc}') from exc
