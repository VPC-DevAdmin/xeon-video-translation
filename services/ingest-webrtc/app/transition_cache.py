"""Load reviewed, content-addressed silent-tail refinements; never modify speech."""
import hashlib
import json
from pathlib import Path
import numpy as np


def refined_frames(source_path, original, target):
    if str(original["kind"]) != "opener_think":
        return original["frames"], False
    source_path = Path(source_path)
    root = source_path.parent.parent / 'transitions'
    manifest_path = root / 'manifest.json'
    if target is None or not manifest_path.is_file():
        return original['frames'], False
    manifest = json.loads(manifest_path.read_text())
    if manifest.get('policy') != 'experimental-flow-tail-v1' or not manifest.get('reviewed'):
        return original['frames'], False
    target_hash = hashlib.sha256(np.ascontiguousarray(target).tobytes()).hexdigest()
    if manifest.get('target_frame_sha256') != target_hash:
        return original['frames'], False
    row = next((r for r in manifest['rows'] if Path(r['file']).name == source_path.name), None)
    if row is None:
        return original['frames'], False
    candidate_path = root / source_path.name
    if hashlib.sha256(source_path.read_bytes()).hexdigest() != row['source_sha256']:
        return original['frames'], False
    if hashlib.sha256(candidate_path.read_bytes()).hexdigest() != row['candidate_sha256']:
        return original['frames'], False
    with np.load(candidate_path, allow_pickle=False) as data:
        frames = data['frames']
        count = row['changed_frames']
        if count != 4 or frames.shape != original['frames'].shape or frames.dtype != np.uint8:
            return original['frames'], False
        if any(not np.array_equal(data[k], original[k]) for k in ('audio48','kind','text','pose')):
            return original['frames'], False
        if not np.array_equal(frames[:-count], original['frames'][:-count]):
            return original['frames'], False
        if np.any(original['audio48'][max(0,len(frames)-count-1)*48000//25:]):
            return original['frames'], False
        return frames, True


def listening_frames(source_path, original):
    """Use a reviewed long listening take; keep the original cache as rollback.

    Hashes bind this to the exact portrait/render cache. Validate motion bounds
    again at load time; a corrupt or stale candidate must not replace the idle.
    """
    source = Path(source_path)
    root = source.parent / 'listening'
    try:
        manifest = json.loads((root / 'manifest.json').read_text())
        candidate = root / 'listening.npz'
        if (manifest.get('policy') != 'bounded-listening-v1' or manifest.get('reviewed') is not True
                or manifest.get('fps') != 25 or manifest.get('frames') != 300
                or hashlib.sha256(source.read_bytes()).hexdigest() != manifest.get('source_sha256')
                or hashlib.sha256(candidate.read_bytes()).hexdigest() != manifest.get('candidate_sha256')):
            return original, False
        with np.load(candidate, allow_pickle=False) as data:
            frames = data['idle']
        if frames.shape != (300, *original.shape[1:]) or frames.dtype != np.uint8:
            return original, False
        sample = frames[:, ::8, ::8].astype(np.int16)
        anchor = original[0, ::8, ::8].astype(np.int16)
        if np.abs(sample-anchor).mean((1,2,3)).max() > 6 or np.abs(sample[-1]-sample[0]).mean() > 2:
            return original, False
        return frames, True
    except (OSError, ValueError, KeyError, TypeError):
        return original, False
