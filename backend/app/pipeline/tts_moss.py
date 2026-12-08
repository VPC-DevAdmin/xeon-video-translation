"""Client for the independent CUDA-only quality voice service."""
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import queue
import secrets
import threading
import time
import urllib.error
import urllib.request
from ..config import settings
from . import tts_maya

# Every language the model documents (services/tts-moss/app/engine.py names them).
MOSS_LANGUAGES = {'en', 'es', 'fr', 'de', 'it', 'pt', 'zh', 'yue', 'ja', 'ko', 'ru', 'ar', 'cs', 'da', 'nl', 'fi', 'el',
                  'he', 'hi', 'hu', 'mk', 'ms', 'fa', 'pl', 'ro', 'sw', 'sv', 'tl', 'th', 'tr', 'vi'}
# The languages of the quality voice path: these, and the ones the maya2 service speaks.
# A line in one of the latter goes there (it has no style control; pace is fitted afterwards).
LANGUAGES = MOSS_LANGUAGES | tts_maya.languages()
CODEC_REVISION = '3cd226ba2947efa357ef453bcad111b6eafba782'
POLICY = 'moss-tts-v1.5-cuda-v1'
REVISION = 'cdd3b911b1585e3f2dbc7775ef10f9926f58850a'


_replicas = {}
_replicas_lock = threading.Lock()


def urls():
    """Identical replicas of the voice service; the single service when none are listed."""
    from .. import gpu_sets
    held = gpu_sets.current()
    if held is not None:
        return list(held[1])
    listed = [value.strip().rstrip('/') for value in settings.tts_moss_urls.split(',') if value.strip()]
    return listed or [settings.tts_moss_url.rstrip('/')]


class Ahead:
    """A request made before it is known to be needed.

    It takes a replica only when no needed request is waiting for one, and not in
    its first second, when the lines of a span are still asking for theirs.
    `needed` turns it into an ordinary request; `dropped` withdraws it while it waits.
    """
    def __init__(self):
        self.needed = threading.Event()
        self.dropped = threading.Event()
        self.since = time.monotonic()

    def waiting(self):
        return not self.needed.is_set() and time.monotonic()-self.since < 1.0

    def rank(self):
        return 0 if self.needed.is_set() else 1


class Withdrawn(Exception):
    pass


class _Replicas:
    def __init__(self, listed):
        self.free = list(listed)
        self.turn = threading.Condition()
        self.queue = []
        self.arrivals = 0

    def take(self, ahead):
        with self.turn:
            self.arrivals += 1
            ticket = (self.arrivals, ahead)
            self.queue.append(ticket)
            try:
                while True:
                    if ahead is not None and ahead.dropped.is_set():
                        raise Withdrawn()
                    first = min(self.queue, key=lambda t: (t[1].rank() if t[1] is not None else 0, t[0]))
                    if self.free and first is ticket and not (ahead is not None and ahead.waiting()):
                        return self.free.pop(0)
                    # A request made ahead changes rank without telling this queue.
                    self.turn.wait(None if all(t[1] is None for t in self.queue) else .05)
            finally:
                self.queue.remove(ticket)
                self.turn.notify_all()

    def give(self, url):
        with self.turn:
            self.free.append(url)
            self.turn.notify_all()


@contextmanager
def _replica(ahead=None):
    with _replicas_lock:
        listed = tuple(urls())
        pool = _replicas.get(listed)
        if pool is None:
            pool = _replicas[listed] = _Replicas(listed)
    url = pool.take(ahead)
    try:
        yield url
    finally:
        pool.give(url)


def synthesize(text, language, reference, output, *, style='neutral', target_seconds=None, seed=None):
    if language in tts_maya.languages():
        return tts_maya.synthesize(text, language, reference, output, target_seconds=target_seconds, seed=seed)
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


def synthesize_many(text, language, reference, takes, *, style='neutral', target_seconds=None, ahead=None):
    """Takes of one line that differ only in seed, made in one pass on one replica.

    `takes` is [(output, seed)]. Returns their reports in order, or None when the
    request was made ahead and withdrawn before it reached a replica.
    """
    if language in tts_maya.languages():
        # No replica to wait for, and a take costs a second: made ahead unless already given up.
        if ahead is not None and ahead.dropped.is_set():
            return None
        return tts_maya.synthesize_many(text, language, reference, takes, target_seconds=target_seconds)
    payload = {'text':text, 'language':language, 'reference_path':str(reference), 'style':style,
               'target_seconds':target_seconds,
               'takes':[{'seed':seed, 'output_path':str(output)} for output, seed in takes]}
    try:
        with _replica(ahead) as url:
            request = urllib.request.Request(url+'/synthesize-batch',
                data=json.dumps(payload).encode(), headers={'Content-Type':'application/json'})
            with urllib.request.urlopen(request, timeout=settings.tts_moss_timeout_seconds) as response:
                result = json.load(response)
    except Withdrawn:
        return None
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f'MOSS CUDA service rejected speech: {exc.read().decode()[:1000]}') from exc
    except (OSError, ValueError) as exc:
        raise RuntimeError(f'MOSS CUDA service unavailable: {exc}') from exc
    reports = result.get('reports') or []
    if result.get('status') != 'ok' or len(reports) != len(takes):
        raise RuntimeError('Unverified MOSS output or incompatible GPU service')
    for (output, seed), report in zip(takes, reports):
        path = Path(output)
        if (report.get('policy') != POLICY or report.get('model_revision') != REVISION
            or report.get('codec_revision') != CODEC_REVISION or report.get('seed') != seed
            or report.get('devices') != {'language_model':'cuda','codec_encoder':'cuda','codec_decoder':'cuda'}
            or report.get('codec_dtype') != 'float32'
            or report.get('cpu_offload') is not False or not path.is_file()
            or report.get('sha256') != hashlib.sha256(path.read_bytes()).hexdigest()):
            raise RuntimeError('Unverified MOSS output or incompatible GPU service')
    return reports
