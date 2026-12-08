"""Shared-volume client for the CUDA-only TBDub Student renderer."""
import json
import urllib.error
import http.client
import urllib.request
from contextlib import contextmanager
from functools import lru_cache
import queue
import threading
import time
from ...config import settings
from ..lipsync import LipsyncError, LipsyncResult

SOURCE_REVISION = '19e18e4ba8e2a19e6716cb38110ee2de1dae9bb3'
CHECKPOINTS = {'student': '4e86900f9744b3650bfe58451ae89b3afba758233a3edf5947516268c1ea11e6',
               'teacher': 'e73483dfde3b960d3d22f85e356c378067ccd3cff81f3b668d92167b8de605d0'}


def expected_model():
    """(variant, steps, checkpoint) the workers must be running, from settings."""
    variant = settings.tbdub_variant
    return variant, 2 if variant == 'student' else settings.tbdub_teacher_steps, CHECKPOINTS[variant]
_local = threading.local()


def endpoints():
    from ... import gpu_sets
    held = gpu_sets.current()
    if held is not None:
        return held[0]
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
    variant, steps, checkpoint = expected_model()
    return (ready.get('source_revision') == SOURCE_REVISION and ready.get('steps') == steps
            and ready.get('variant') == variant and ready.get('cpu_offload') is False
            and ready.get('checkpoint_sha256') == checkpoint)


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


_owed = 0
_owed_lock = threading.Lock()


@contextmanager
def first_takes(indices):
    """Hold a replica back for each window that has yet to start its first take.

    Yields `settle(index)`, to call once that window has its replica (or will not
    need one). Until then a second take is not given the replica the window is
    about to ask for: a first take waiting behind someone's optional second take
    would cost that window a whole render.
    """
    global _owed
    owed = set(indices)
    with _owed_lock:
        _owed += len(owed)
    def settle(index):
        global _owed
        with _owed_lock:
            if index in owed:
                owed.discard(index)
                _owed -= 1
    try:
        yield settle
    finally:
        for index in list(owed):
            settle(index)


@contextmanager
def renderer_session(leased=None):
    """Lease one replica across the initial pass and all quality retakes.

    Separate processes isolate RNG and conditioning caches. A process-wide
    lease queue also bounds concurrent jobs; each GPU keeps one warm engine.
    `leased` is called as soon as the replica is held.
    """
    if getattr(_local, 'url', None):
        if leased: leased()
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
    if leased: leased()
    try:
        with urllib.request.urlopen(url+'/ready', timeout=30) as response:
            ready = json.load(response)
        if not _valid_worker(ready):
            raise LipsyncError('TBDub replica differs from the frozen quality model')
        yield url
    finally:
        _local.url = None
        available.put(url)


@contextmanager
def spare_renderer_session():
    """A second replica for a render that runs alongside this job's leased one.

    Call it in the thread that will do that render. Yields None when every replica
    is busy or spoken for by a window's first take: the caller then does the work
    afterwards on its own lease, so a job never waits here while holding a replica
    another job needs.
    """
    available = _workers(endpoints())
    try:
        with _owed_lock:
            if available.qsize() <= _owed:
                raise queue.Empty
            url = available.get_nowait()
    except queue.Empty:
        yield None
        return
    _local.url = url
    _local.queue_seconds = 0.
    try:
        with urllib.request.urlopen(url+'/ready', timeout=30) as response:
            ready = json.load(response)
        if not _valid_worker(ready):
            raise LipsyncError('TBDub replica differs from the frozen quality model')
        yield url
    finally:
        _local.url = None
        available.put(url)


def _await_worker(url, seconds=180):
    """True once a renderer that dropped a request answers as the frozen model again."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        time.sleep(5)
        try:
            with urllib.request.urlopen(url+'/ready', timeout=10) as response:
                if _valid_worker(json.load(response)):
                    return True
        except (OSError, ValueError):
            continue
    return False


def run(video_in,audio_in,output_path,progress=None,quality_overrides=None):
    with renderer_session() as url:
        return _run(url,video_in,audio_in,output_path,progress,quality_overrides)


def _run(url,video_in,audio_in,output_path,progress,quality_overrides):
    payload={'video_path':str(video_in),'audio_path':str(audio_in),'output_path':str(output_path)}
    for key in ('face_track_source','face_track_offset_frames','face_track_identity','output_start_frame','output_end_frame','seed','verify_pixels','fade_in_frames','trail_frames','head_frames','paste_decision_offset_frames','paste_decision_frames'):
        value=(quality_overrides or {}).get(key)
        if value is not None: payload[key]=value
    req=urllib.request.Request(url+'/lipsync',data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
    for attempt in (0, 1):
        try:
            with urllib.request.urlopen(req,timeout=settings.tbdub_timeout_seconds) as response:
                result=json.load(response)
            break
        except urllib.error.HTTPError as exc:
            try: detail=json.load(exc).get('detail')
            except Exception: detail=exc.reason
            raise LipsyncError(f'TBDub rejected render (HTTP {exc.code}): {detail}') from exc
        except (urllib.error.URLError, http.client.HTTPException, ConnectionError) as exc:
            # The renderer process died mid-render (seen: "double free or corruption" in
            # native code). Its container restarts by itself; wait for it and render once more.
            if attempt or isinstance(getattr(exc, 'reason', None), TimeoutError) or not _await_worker(url):
                raise LipsyncError(f'TBDub GPU service unavailable: {getattr(exc, "reason", exc)}') from exc
    if result.get('status')!='ok' or not output_path.is_file() or output_path.stat().st_size==0:
        raise LipsyncError('TBDub did not produce a complete output file')
    report = result.get('report', {})
    _, steps, checkpoint = expected_model()
    if (report.get('checkpoint_sha256') != checkpoint or report.get('steps') != steps
            or report.get('source_revision') != SOURCE_REVISION or report.get('cpu_offload') is not False):
        raise LipsyncError('TBDub output failed the frozen model contract')
    report['worker_url'] = url
    report['worker_queue_seconds'] = _local.queue_seconds
    output_path.with_suffix('.quality.json').write_text(json.dumps(report, indent=2))
    if progress: progress(1.0)
    return LipsyncResult(backend='tbdub',output_path=output_path.name,passthrough=False)


def apply_face_tail(video, patch, output, roi, start_frame, patch_start_frame, frames, primary_roi=None, fade=True, blend_mouth=False, blend_frames=None):
    with renderer_session() as url:
        try:
            return _apply_face_tail(url, video, patch, output, roi, start_frame, patch_start_frame, frames, primary_roi, fade, blend_mouth, blend_frames)
        except LipsyncError as exc:
            if 'layering failed' not in str(exc):
                raise
            # The renderer process died mid-request (seen once: a fault inside the GPU
            # driver library). Its container restarts by itself; wait for it and try once more.
            if not _await_worker(url):
                raise
            return _apply_face_tail(url, video, patch, output, roi, start_frame, patch_start_frame, frames, primary_roi, fade, blend_mouth, blend_frames)


def _apply_face_tail(url, video, patch, output, roi, start_frame, patch_start_frame, frames, primary_roi, fade=True, blend_mouth=False, blend_frames=None):
    payload={'video_path':str(video),'patch_path':str(patch),'output_path':str(output),
        'roi':roi,'primary_roi':primary_roi,'start_frame':start_frame,
        'patch_start_frame':patch_start_frame,'frames':frames,'fade':bool(fade),**({'blend_mouth':True} if blend_mouth else {}),**({'blend_frames':int(blend_frames)} if blend_frames else {})}
    req=urllib.request.Request(url+'/face-tail',
        data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
    try:
        with urllib.request.urlopen(req,timeout=settings.tbdub_timeout_seconds) as response:
            result=json.load(response)
    except (OSError,ValueError) as exc:
        raise LipsyncError(f'TBDub face-tail layering failed: {exc}') from exc
    if (result.get('status')!='ok' or result.get('output_path')!=str(output)
            or result.get('report',{}).get('policy')!='tbdub-face-settle-v1'
            or not output.is_file() or output.stat().st_size==0):
        raise LipsyncError('TBDub did not verify the face-tail output')
    return result['report']
