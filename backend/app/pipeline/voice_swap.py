"""The voice a job needs, on a system whose second GPU holds one extra voice at a time.

On two GPUs the card with the translation LLM has room for a second MOSS replica or
the maya2 voice, not both (9 Dec 2026: 93 GB of 98 with two MOSS replicas). When
`TTS_VOICE_SWAP_URL` names the voice-swap service, a job in a maya2 language has that
voice brought in before it speaks, and the MOSS replica is put back once no such job
has followed for `TTS_VOICE_SWAP_IDLE_SECONDS`. Unset, nothing here does anything.
"""
import json
import logging
import threading
import urllib.error
import urllib.request
from contextlib import contextmanager

from ..config import settings
from . import tts_maya

log = logging.getLogger(__name__)
_lock = threading.Lock()
_active = 0
_generation = 0


def enabled():
    return bool(settings.tts_voice_swap_url.strip()) and bool(tts_maya.languages())


def _post(want):
    request = urllib.request.Request(settings.tts_voice_swap_url.rstrip('/') + '/voice',
        data=json.dumps({'want': want}).encode(), headers={'Content-Type': 'application/json'})
    try:
        with urllib.request.urlopen(request, timeout=settings.tts_voice_swap_timeout_seconds) as response:
            result = json.load(response)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f'The voice swap to {want} failed: {exc.read().decode()[:500]}') from exc
    except (OSError, ValueError) as exc:
        raise RuntimeError(f'The voice-swap service is unavailable: {exc}') from exc
    if result.get('loaded') != want:
        raise RuntimeError(f'The voice-swap service did not load the {want} voice: {result}')
    return result


def _restore(generation):
    with _lock:
        # A job that started since this was scheduled chooses the voice itself.
        if generation != _generation or _active:
            return
        try:
            result = _post('moss')
            log.info('MOSS replica restored after the last maya2 job (%.1f s)', result.get('seconds', 0))
        except RuntimeError as exc:
            log.warning('could not restore the MOSS replica: %s', exc)


@contextmanager
def voice_for(language):
    """Hold the voice `language` is spoken by for the length of a job. Yields the swap
    report, or None when swapping is off."""
    global _active, _generation
    if not enabled():
        yield None
        return
    want = 'maya' if language in tts_maya.languages() else 'moss'
    with _lock:
        _generation += 1
        result = _post(want)
        _active += 1
    if result.get('changed'):
        log.info('voice swapped to %s for %s in %.1f s', want, language, result.get('seconds', 0))
    try:
        yield result
    finally:
        with _lock:
            _active -= 1
            generation = _generation
        if want == 'maya':
            timer = threading.Timer(settings.tts_voice_swap_idle_seconds, _restore, args=(generation,))
            timer.daemon = True
            timer.start()
