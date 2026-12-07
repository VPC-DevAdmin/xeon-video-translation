"""Client for the independent CUDA-only quality voice service."""
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import queue
import secrets
import threading
import urllib.error
import urllib.request
from ..config import settings

LANGUAGES = {'en', 'es'}
CODEC_REVISION = '3cd226ba2947efa357ef453bcad111b6eafba782'
POLICY = 'moss-tts-v1.5-cuda-v1'
REVISION = 'cdd3b911b1585e3f2dbc7775ef10f9926f58850a'


_replicas = None
_replicas_lock = threading.Lock()


def urls():
    """Identical replicas of the voice service; the single service when none are listed."""
    listed = [value.strip().rstrip('/') for value in settings.tts_moss_urls.split(',') if value.strip()]
    return listed or [settings.tts_moss_url.rstrip('/')]


@contextmanager
def _replica():
    # One request per replica at a time: each holds one model on one GPU.
    global _replicas
    with _replicas_lock:
        if _replicas is None or _replicas[0] != urls():
            pool = queue.Queue()
            for url in urls():
                pool.put(url)
            _replicas = (urls(), pool)
        pool = _replicas[1]
    url = pool.get()
    try:
        yield url
    finally:
        pool.put(url)


def synthesize(text, language, reference, output, *, style='neutral', target_seconds=None, seed=None):
    payload = {'text':text, 'language':language, 'reference_path':str(reference),
               'output_path':str(output), 'style':style, 'target_seconds':target_seconds,
               'seed':secrets.randbelow(2**31) if seed is None else seed}
    try:
        with _replica() as url:
            request = urllib.request.Request(url+'/synthesize',
                data=json.dumps(payload).encode(), headers={'Content-Type':'application/json'})
            with urllib.request.urlopen(request, timeout=settings.tts_moss_timeout_seconds) as response:
                result = json.load(response)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f'MOSS CUDA service rejected speech: {exc.read().decode()[:1000]}') from exc
    except (OSError, ValueError) as exc:
        raise RuntimeError(f'MOSS CUDA service unavailable: {exc}') from exc
    report = result.get('report') or {}
    path = Path(output)
    if (result.get('status') != 'ok' or result.get('output_path') != str(path)
        or report.get('policy') != POLICY or report.get('model_revision') != REVISION
        or report.get('codec_revision') != CODEC_REVISION
        or report.get('devices') != {'language_model':'cuda','codec_encoder':'cuda','codec_decoder':'cuda'}
        or report.get('codec_dtype') != 'float32'
        or report.get('cpu_offload') is not False or not path.is_file()
        or report.get('sha256') != hashlib.sha256(path.read_bytes()).hexdigest()):
        raise RuntimeError('Unverified MOSS output or incompatible GPU service')
    return report
