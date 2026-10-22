"""Prepare a bounded, twelve-second listening take with two complete blinks.

Run inside the existing FlashHead/LivePortrait image while sessions are idle.
Does not modify source speech, acknowledgements, or the thinking gesture. The
candidate remains disabled until its manifest is reviewed and enabled.
"""
import argparse
import hashlib
import json
import math
import tempfile
from pathlib import Path

import cv2
import numpy as np
from app import pose


def motion(index, frames=300, fps=25):
    t = index / fps
    phase = 2 * math.pi * index / frames
    # Whole cycles return smoothly to the reference pose at the wrap.
    pitch = .35 * math.sin(phase)
    yaw = .55 * math.sin(2 * phase)
    eyes_x = .45 * math.sin(phase)
    eyes_y = .25 * math.sin(2 * phase)
    blink = max(blink_closure(t - at) for at in (3.2, 8.8))
    return pitch, yaw, eyes_x, eyes_y, blink


# Closure (0 open .. 1 shut) through a blink: shut in 2 frames, held 1, reopened over 4.
# A slow, partial closure leaves warped half-lids with the iris showing through them.
BLINK = (0.0, 0.55, 1.0, 1.0, 0.7, 0.4, 0.15, 0.0)


def blink_closure(dt, fps=25):
    if dt < 0:
        return 0.0
    i = int(round(dt * fps))
    return BLINK[i] if i < len(BLINK) else 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    source, out = Path(args.source), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with np.load(source, allow_pickle=False) as data:
        anchor = data['idle'][0]
    pipeline = pose._load()
    frames = []
    with tempfile.TemporaryDirectory() as directory:
        path = str(Path(directory) / 'anchor.png')
        cv2.imwrite(path, cv2.cvtColor(anchor, cv2.COLOR_RGB2BGR))
        eye, lip = pipeline.init_retargeting_image(2.3, 0, 0, path)
        for i in range(300):
            p, y, ex, ey, blink = motion(i)
            _, rgb = pipeline.execute_image_retargeting(
                eye * (1 - blink), lip, p, y, 0., 0., 0., 1.,
                0., 0., 0., 0., 0., 0., 0., ex, ey, path, 2.3, True, True)
            frames.append(np.asarray(rgb, dtype=np.uint8))
    frames = np.stack(frames)
    path = out / 'listening.npz'
    np.savez_compressed(path, idle=frames)
    sample = frames[:, ::8, ::8].astype(np.int16)
    manifest = {'policy': 'bounded-listening-v1', 'reviewed': False,
                'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
                'candidate_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                'fps': 25, 'frames': 300, 'blink_times_seconds': [3.2, 8.8],
                'anchor_delta_max': float(np.abs(sample-anchor[::8, ::8]).mean((1,2,3)).max()),
                'wrap_delta': float(np.abs(sample[-1]-sample[0]).mean())}
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print(json.dumps(manifest))


if __name__ == '__main__':
    main()
