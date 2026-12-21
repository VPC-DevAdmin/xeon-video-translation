"""Internal TBDub GPU service. One warm model per service/GPU, serialized inference."""
import asyncio
from contextlib import asynccontextmanager
import os
from pathlib import Path
import threading
from typing import Literal
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, ConfigDict
from .engine import Engine, POLICY, SOURCE_REVISION, STUDENT_SHA256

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
    face_track_identity:int|None=Field(None,ge=0,le=15)
    output_start_frame:int=Field(0,ge=0)
    output_end_frame:int|None=Field(None,gt=0)
    seed:int=Field(42,ge=0,le=2**31-1)
    verify_pixels:bool=False  # Internal acceptance replay; no effect on sampling.
    color_mode:Literal['baseline','stable_skin']='baseline'
    crop_mode:Literal['fixed','tracked']='fixed'
    learned_video_checks:bool=False
    encoded_video_checks:bool=False
    export_speech_patch:bool=False
    stabilize_matte:bool=False
    source_detail_strength:float=Field(0,ge=0,le=.5,allow_inf_nan=False)
    motion_context_path:str|None=None
    motion_context_start_frame:int=Field(0,ge=0)
    motion_context_sha256:str|None=Field(None,pattern=r'^[0-9a-f]{64}$')
    motion_source_sha256:str|None=Field(None,pattern=r'^[0-9a-f]{64}$')
    motion_face_identity:int|None=Field(None,ge=0,le=15)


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
    return {'status':'ok','policy':POLICY,'source_revision':SOURCE_REVISION,'checkpoint_sha256':STUDENT_SHA256,
            'variant':'student','steps':2,'gpu':_engine.gpu,'cpu_offload':False,'load_seconds':_engine.load_seconds,
            'conditioning_cache':_engine.conditioning.audit(),
            'compositing_policy':_engine.face_parser.audit()['policy'],
            'face_parser':_engine.face_parser.audit(),
            'encoder':os.environ.get('TBDUB_ENCODER','legacy'),
            'gpu_uuid':getattr(_engine,'gpu_uuid',None),
            'quality_capabilities':['decoded-video-review-v1','exterior-matte-stabilization-v1','generated-motion-context-v1','aligned-face-settle-v2','outgoing-face-review-v1','aligned-source-texture-v1','source-detail-ablation-v1']}


@app.post('/lipsync')
def render(req:RenderRequest):
    inputs=[checked_path(req.video_path),checked_path(req.audio_path)]
    if req.face_track_source: inputs.append(checked_path(req.face_track_source))
    if req.motion_context_path: inputs.append(checked_path(req.motion_context_path))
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


class DetailRequest(BaseModel):
    model_config=ConfigDict(extra='forbid')
    video_path:str
    output_dir:str
    roi:tuple[int,int,int]
    start_frame:int=Field(0,ge=0)
    frames:int=Field(17,ge=5,le=33)


@app.post('/detail-audit')
def detail_audit(req:DetailRequest):
    source=checked_path(req.video_path)
    out=checked_path(req.output_dir,exists=False)
    if out==source or source.is_relative_to(out):raise HTTPException(400,'Use a separate fresh directory')
    if _engine is None:raise HTTPException(503,'GPU models are still loading')
    from .detail_audit import audit
    try:
        with _lock:return audit(_engine,req)
    except ValueError as exc:raise HTTPException(422,str(exc)) from exc


class BoundaryRequest(BaseModel):
    model_config=ConfigDict(extra='forbid')
    video_path:str


@app.post('/boundaries')
def boundaries(req:BoundaryRequest):
    source=checked_path(req.video_path)
    if _engine is None:raise HTTPException(503,'GPU service is loading')
    from .boundaries import detect
    with _lock:return detect(source)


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
            report=apply_patch(req,_engine.face_parser)
        return {'status':'ok','output_path':str(output),'report':report}
    except ValueError as exc:
        raise HTTPException(422,str(exc)) from exc
    except Exception as exc:
        raise HTTPException(500,f'{type(exc).__name__}: {exc}') from exc


class ReviewWindow(BaseModel):
    model_config=ConfigDict(extra='forbid')
    start_frame:int=Field(ge=0)
    end_frame:int=Field(gt=0)
    roi:tuple[int,int,int]
    frame_rois:list[tuple[int,int,int]]|None=Field(None,max_length=450)


class VideoReviewRequest(BaseModel):
    model_config=ConfigDict(extra='forbid')
    video_path:str
    source_path:str
    audio_path:str
    source_first_frame:int=Field(0,ge=0)
    audio_offset_frames:int=Field(0,ge=0)
    windows:list[ReviewWindow]=Field(min_length=1,max_length=512)
    cut_frames:list[int]=Field(default_factory=list,max_length=10000)
    handoffs:list[ReviewWindow]=Field(default_factory=list,max_length=512)


@app.post('/video-review')
def video_review(req:VideoReviewRequest):
    for path in (req.video_path,req.source_path,req.audio_path):checked_path(path)
    if _engine is None:raise HTTPException(503,'GPU service is loading')
    from .export_review import review
    try:
        with _lock:return review(req,_engine.face_parser)
    except ValueError as exc:raise HTTPException(422,str(exc)) from exc
    except Exception as exc:raise HTTPException(500,f'{type(exc).__name__}: {exc}') from exc
