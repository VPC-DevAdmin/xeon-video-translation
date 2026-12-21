"""Shared-volume client for the CUDA-only TBDub Student renderer."""
import json
import urllib.error
import urllib.request
from contextlib import contextmanager
from functools import lru_cache
import queue
import threading
import time
from ...config import settings
from ..lipsync import LipsyncError, LipsyncResult

SOURCE_REVISION = '19e18e4ba8e2a19e6716cb38110ee2de1dae9bb3'
CHECKPOINT_SHA256 = '4e86900f9744b3650bfe58451ae89b3afba758233a3edf5947516268c1ea11e6'
COMPOSITING_POLICY = 'head-union-exterior-cuda-v2'
_local = threading.local()


def endpoints():
    configured = settings.tbdub_service_urls or settings.tbdub_service_url
    urls = tuple(dict.fromkeys(url.strip().rstrip('/') for url in configured.split(',') if url.strip()))
    if not urls:
        raise LipsyncError('Configure at least one TBDub GPU worker')
    return urls


@lru_cache(maxsize=8)
def _workers(urls):
    available = queue.Queue()
    for url in urls:
        available.put(url)
    return available


def worker_count():
    return min(len(endpoints()), settings.tbdub_max_parallel_windows)


def _valid_worker(ready):
    return (ready.get('source_revision') == SOURCE_REVISION and ready.get('steps') == 2
            and ready.get('variant') == 'student' and ready.get('cpu_offload') is False
            and ready.get('checkpoint_sha256') == CHECKPOINT_SHA256
            and ready.get('compositing_policy') == COMPOSITING_POLICY
            and ready.get('face_parser',{}).get('device') == 'cuda')


def wait_for_workers(timeout=60):
    """Deployment readiness barrier; fail immediately on incompatible models."""
    pending = set(endpoints())
    deadline = time.monotonic()+timeout
    reports = {}
    while pending and time.monotonic()<deadline:
        for url in tuple(pending):
            remaining = deadline-time.monotonic()
            if remaining <= 0:
                break
            try:
                with urllib.request.urlopen(url+'/ready',timeout=min(2,remaining)) as response:
                    ready = json.load(response)
            except (OSError,ValueError):
                continue
            if not _valid_worker(ready):
                raise LipsyncError('TBDub replica differs from the frozen quality model: '+url)
            reports[url] = ready
            pending.remove(url)
        if pending:
            time.sleep(min(1,max(0,deadline-time.monotonic())))
    if pending:
        raise LipsyncError('TBDub workers did not become ready: '+', '.join(sorted(pending)))
    return reports


@contextmanager
def renderer_session():
    """Lease one replica across the initial pass and all quality retakes.

    Separate processes isolate RNG and conditioning caches. A process-wide
    lease queue also bounds concurrent jobs; each GPU keeps one warm engine.
    """
    if getattr(_local, 'url', None):
        yield _local.url
        return
    available = _workers(endpoints())
    began = time.perf_counter()
    try:
        url = available.get(timeout=settings.tbdub_timeout_seconds)
    except queue.Empty as exc:
        raise LipsyncError('TBDub worker queue timed out') from exc
    _local.url = url
    _local.queue_seconds = time.perf_counter() - began
    try:
        with urllib.request.urlopen(url+'/ready', timeout=30) as response:
            ready = json.load(response)
        if not _valid_worker(ready):
            raise LipsyncError('TBDub replica differs from the frozen quality model')
        yield url
    finally:
        _local.url = None
        available.put(url)


def run(video_in,audio_in,output_path,progress=None,quality_overrides=None):
    with renderer_session() as url:
        return _run(url,video_in,audio_in,output_path,progress,quality_overrides)


def _run(url,video_in,audio_in,output_path,progress,quality_overrides):
    payload={'video_path':str(video_in),'audio_path':str(audio_in),'output_path':str(output_path)}
    for key in ('face_track_source','face_track_offset_frames','face_track_identity','output_start_frame','output_end_frame','seed','verify_pixels','color_mode','crop_mode','learned_video_checks','encoded_video_checks','export_speech_patch','stabilize_matte','source_detail_strength','motion_context_path','motion_context_start_frame','motion_context_sha256','motion_source_sha256','motion_face_identity'):
        value=(quality_overrides or {}).get(key)
        if value is not None: payload[key]=value
    req=urllib.request.Request(url+'/lipsync',data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
    try:
        with urllib.request.urlopen(req,timeout=settings.tbdub_timeout_seconds) as response:
            result=json.load(response)
    except urllib.error.HTTPError as exc:
        try: detail=json.load(exc).get('detail')
        except Exception: detail=exc.reason
        raise LipsyncError(f'TBDub rejected render (HTTP {exc.code}): {detail}') from exc
    except urllib.error.URLError as exc:
        raise LipsyncError(f'TBDub GPU service unavailable: {exc.reason}') from exc
    if result.get('status')!='ok' or not output_path.is_file() or output_path.stat().st_size==0:
        raise LipsyncError('TBDub did not produce a complete output file')
    report = result.get('report', {})
    if (report.get('checkpoint_sha256') != CHECKPOINT_SHA256 or report.get('steps') != 2
            or report.get('source_revision') != SOURCE_REVISION or report.get('cpu_offload') is not False
            or report.get('compositing_policy') != COMPOSITING_POLICY
            or report.get('face_parser',{}).get('device') != 'cuda'):
        raise LipsyncError('TBDub output failed the frozen model contract')
    if payload.get("export_speech_patch"):
        from ...checkpoints import digest
        patch = output_path.with_suffix(".speech.npz")
        evidence = report.get("speech_patch") or {}
        start = payload.get("face_track_offset_frames", 0) + payload.get("output_start_frame", 0)
        if (evidence.get("start") != start or evidence.get("frames") != report.get("frames")
                or not patch.is_file() or evidence.get("sha256") != digest(patch)):
            raise LipsyncError("TBDub speech edit did not match the selected window")
    strength=payload.get('source_detail_strength',0)
    if strength:
        detail=report.get('source_detail') or {}
        if (detail.get('policy')!='aligned-source-texture-v1' or detail.get('strength')!=strength
            or detail.get('device')!='cuda' or detail.get('cpu_offload') is not False
            or detail.get('baseline_color_fit_frozen') is not True or not detail.get('rows')
            or any(row.get('protected_pixels_changed')!=0 for row in detail['rows'])):
            raise LipsyncError('TBDub source detail transfer lacks verified mouth protection')
    report['worker_url'] = url
    report['worker_queue_seconds'] = _local.queue_seconds
    output_path.with_suffix('.quality.json').write_text(json.dumps(report, indent=2))
    if progress: progress(1.0)
    return LipsyncResult(backend='tbdub',output_path=output_path.name,passthrough=False)


def boundaries(video):
    with renderer_session() as url:
        req=urllib.request.Request(url+'/boundaries',data=json.dumps({'video_path':str(video)}).encode(),
            headers={'Content-Type':'application/json'})
        with urllib.request.urlopen(req,timeout=settings.tbdub_timeout_seconds) as response:result=json.load(response)
    if result.get('policy')!='cuda-shot-boundaries-v1' or result.get('device')!='cuda':
        raise LipsyncError('Unverified GPU shot boundaries')
    return result


def apply_face_tail(video, patch, output, roi, start_frame, patch_start_frame, frames, primary_roi=None):
    with renderer_session() as url:
        return _apply_face_tail(url, video, patch, output, roi, start_frame, patch_start_frame, frames, primary_roi)


def _apply_face_tail(url, video, patch, output, roi, start_frame, patch_start_frame, frames, primary_roi):
    with urllib.request.urlopen(url+'/ready',timeout=30) as response:ready=json.load(response)
    if 'aligned-face-settle-v2' not in ready.get('quality_capabilities',[]):
        raise LipsyncError('GPU worker lacks motion-aligned face settling; update all renderer workers')
    payload={'video_path':str(video),'patch_path':str(patch),'output_path':str(output),
        'roi':roi,'primary_roi':primary_roi,'start_frame':start_frame,
        'patch_start_frame':patch_start_frame,'frames':frames}
    req=urllib.request.Request(url+'/face-tail',
        data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
    try:
        with urllib.request.urlopen(req,timeout=settings.tbdub_timeout_seconds) as response:
            result=json.load(response)
    except (OSError,ValueError) as exc:
        raise LipsyncError(f'TBDub face-tail layering failed: {exc}') from exc
    if (result.get('status')!='ok' or result.get('output_path')!=str(output)
            or result.get('report',{}).get('policy')!='cuda-aligned-face-settle-v2'
            or result.get('report',{}).get('handoff',{}).get('exact_source_endpoint') is not True
            or result.get('report',{}).get('handoff',{}).get('cpu_offload') is not False
            or not output.is_file() or output.stat().st_size==0):
        raise LipsyncError('TBDub did not verify the face-tail output')
    return result['report']


def review_video(video, source, audio, windows, *, cut_frames=(), handoffs=()):
    with renderer_session() as url:
        with urllib.request.urlopen(url+'/ready',timeout=30) as response:ready=json.load(response)
        if 'decoded-video-review-v1' not in ready.get('quality_capabilities',[]):
            raise LipsyncError('GPU worker does not implement decoded-video review')
        if handoffs and 'outgoing-face-review-v1' not in ready.get('quality_capabilities',[]):
            raise LipsyncError('GPU worker lacks outgoing-face appearance review')
        payload={'video_path':str(video),'source_path':str(source),'audio_path':str(audio),
            'windows':windows,'cut_frames':list(cut_frames),'handoffs':list(handoffs)}
        req=urllib.request.Request(url+'/video-review',data=json.dumps(payload).encode(),
            headers={'Content-Type':'application/json'})
        try:
            with urllib.request.urlopen(req,timeout=settings.tbdub_timeout_seconds) as response:return json.load(response)
        except urllib.error.HTTPError as exc:
            detail=exc.read(4096).decode(errors='replace')
            raise LipsyncError(f'Decoded video review failed ({exc.code}): {detail}') from exc
