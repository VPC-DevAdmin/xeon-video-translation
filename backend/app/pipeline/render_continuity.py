"""Portable generated-pixel context with explicit source/identity dependencies."""
from pathlib import Path
from .speech_candidates import sha256


def payload(previous, previous_start, previous_end, left, identity, source_sha256, cuts):
    start=round((left-previous_start)*25)-5
    frames=round((previous_end-previous_start)*25)
    if (identity is None or start<0 or start+5>frames
        or any(round(previous_start*25)<c<=round(left*25) for c in cuts)):
        return {}  # New shot, unavailable context or ambiguous speaker: reset.
    previous=Path(previous)
    if not previous.is_file():raise RuntimeError('Previous generated core is not ready')
    return {'motion_context_path':str(previous),'motion_context_start_frame':start,
        'motion_context_sha256':sha256(previous),'motion_source_sha256':source_sha256,
        'motion_face_identity':identity}


def cache_identity(value):
    return {k:v for k,v in value.items() if k!='motion_context_path'}
