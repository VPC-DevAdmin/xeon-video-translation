"""V3/V4 motion and registered detail checks. Run inside the V4 review directory."""

import json
from pathlib import Path

import cv2 as cv
import numpy as np

from plume import run
from review import camera
from review_v3 import matched

ROWS = [
    ("Trafalgar", "Building focus", "crop=1440:480:480:70,scale=960:320:flags=lanczos"),
    ("Trafalgar", "Fountain", "crop=672:224:0:462,scale=960:320:flags=lanczos"),
    ("Budapest", "Water through the railing", "crop=960:320:960:580"),
    ("Prague", "Current and wake", "crop=960:320:960:310"),
]
PATCHES = {
    "Trafalgar": {
        "curtain": (158, 594, 182, 635),
        "jet": (91, 515, 116, 559),
        "right": (1655, 181, 1870, 399),
        "far": (681, 356, 941, 492),
    },
    "Budapest": {
        "iron": (98, 714, 117, 752),
        "next to post": (131, 714, 142, 752),
        "open water": (170, 714, 261, 752),
        "above bar": (178, 655, 305, 662),
        "under bar": (178, 691, 305, 698),
    },
    "Prague": {
        "weir": (75, 512, 475, 544),
        "river": (1441, 722, 1583, 773),
        "between boat and weir": (1511, 531, 1650, 550),
    },
}


def check_regions(name, version):
    cap = cv.VideoCapture(f"../v{version}/{name}-English.mp4")
    samples = {key: [] for key in PATCHES[name]}
    for n in range(360):
        ok, frame = cap.read()
        assert ok
        y = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        zoom, dx, dy = camera(int((n + 0.5) * 25 / 24) / 25)
        p = cv.getRotationMatrix2D((959.5, 539.5), 0, zoom)
        p[:, 2] += [dx, dy]
        for key, (l, t, r, b) in PATCHES[name].items():
            a = p.copy()
            a[:, 2] += p[:, :2] @ np.float64([l, t])
            patch = cv.warpAffine(
                y, a, (r - l, b - t), flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP
            )
            samples[key].append(cv.GaussianBlur(patch.astype("f"), (0, 0), 1.3))
    cap.release()
    stats = {}
    for key, frames in samples.items():
        arr = np.stack(frames)
        steps = np.sqrt(np.mean(np.diff(arr, axis=0) ** 2, axis=(1, 2)))
        stats[key] = {
            "temporal_sd": float(arr.std(axis=0).mean()),
            "step": float(np.median(steps)),
            "texture": float(
                np.mean(
                    [(a - cv.GaussianBlur(a, (0, 0), 2.5)).std() for a in frames[::30]]
                )
            ),
        }
    return stats


if __name__ == "__main__":
    matched(ROWS, 3)
    stats = {}
    for version in (3, 4):
        stats[version] = {name: check_regions(name, version) for name in PATCHES}
        stats[version]["crest"] = run(f"../v{version}/Trafalgar-English.mp4")
    Path("water.json").write_text(json.dumps(stats, indent=2))
