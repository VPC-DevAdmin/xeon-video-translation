"""Each streaming job's own share of the GPU replicas.

With `STREAM_GPU_SET_SIZE` above zero the renderer and voice replicas are divided,
in the order they are listed, into sets of that many each. A job holds one set from
its first sentence to its last frame, so several jobs run side by side without
waiting on each other's replicas, and the number of sets is the number of jobs
that run at once. List the replicas so that each set's renderers and voices share GPUs.
"""
import contextvars
import queue
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from functools import lru_cache

from .config import settings

_current: contextvars.ContextVar = contextvars.ContextVar('gpu_set', default=None)


def _listed(text):
    return tuple(dict.fromkeys(url.strip().rstrip('/') for url in (text or '').split(',') if url.strip()))


def sets():
    """((renderer urls), (voice urls)) per set; empty when jobs share every replica."""
    size = settings.stream_gpu_set_size
    renderers, voices = _listed(settings.tbdub_service_urls), _listed(settings.tts_moss_urls)
    if size <= 0:
        return ()
    return tuple((renderers[i:i + size], voices[i:i + size]) for i in range(0, min(len(renderers), len(voices)) - size + 1, size))


def count():
    return max(1, len(sets()))


def current():
    """The set held by the job this thread works for, or None."""
    return _current.get()


@lru_cache(maxsize=4)
def _free(available):
    free = queue.Queue()
    for item in available:
        free.put(item)
    return free


@contextmanager
def lease():
    """Hold one set for a job. Yields None when replicas are not divided into sets."""
    available = sets()
    if not available:
        yield None
        return
    free = _free(available)
    held = free.get()
    token = _current.set(held)
    try:
        yield held
    finally:
        _current.reset(token)
        free.put(held)


class JobPool(ThreadPoolExecutor):
    """A thread pool whose work sees the submitting thread's set."""
    def submit(self, fn, /, *args, **kwargs):
        return super().submit(contextvars.copy_context().run, fn, *args, **kwargs)
