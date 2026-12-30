"""Lossless native-rate face track for the locked London English test."""

import json
import os
from fractions import Fraction
from pathlib import Path

import cv2 as cv
import numpy as np
from scene_render.media import probe, reader
from scene_render.prepare import digest
from scene_render.temporal import center_index

SOURCE = Path("../london-e5-v18/original.mp4")
BASE = Path("../london-e5-v19")
SECONDS = int(os.environ.get("E5_RESTORE_SECONDS", "5"))
if SECONDS not in (5, 15):
    raise ValueError("Use the original 5s trial or the 15s V21 extension")
START, COUNT, SIDE = 437, 25 * SECONDS, 416
RATE = Fraction(60)
FIRST, LENGTH = center_index(START, RATE) - 10, 60 * SECONDS + 21


def baseline():
    meta = json.loads((BASE / "V19Mix.scene.json").read_text())
    if (
        meta["start"] != START
        or meta["profile"]["scale"] != 0.85
        or meta["analysis"]["source"] != digest(SOURCE)
        or Fraction(probe(SOURCE)["avg_frame_rate"]) != RATE
    ):
        raise ValueError("Need V19Mix 85% and original 60 Hz source")
    return meta


def main():
    meta = baseline()
    coords = []
    out = cv.VideoWriter("track.mkv", cv.VideoWriter_fourcc(*"FFV1"), 60, (SIDE, SIDE))
    if not out.isOpened():
        raise RuntimeError("Missing FFV1")
    # Decode from t=0. Trimming without resetting timestamps in the rawvideo
    # pipe can duplicate the first frame to fill the leading timestamp gap.
    with reader(SOURCE, 0, native=True) as read:
        for _ in range(FIRST):
            read()
        warm = [read() for _ in range(11)]
        template = cv.cvtColor(warm[-1][221:300, 820:980], cv.COLOR_RGB2GRAY)
        for i in range(LENGTH):
            f = warm[i] if i < len(warm) else read()
            patch = cv.cvtColor(f[160:360, 730:1090], cv.COLOR_RGB2GRAY)
            _, score, _, (u, v) = cv.minMaxLoc(
                cv.matchTemplate(patch, template, cv.TM_CCOEFF_NORMED)
            )
            if score < 0.50:
                raise ValueError((i, score))
            x, y = 704 + u - 90, 48 + v - 61
            coords.append((x, y, round(score, 4)))
            out.write(cv.cvtColor(f[y : y + SIDE, x : x + SIDE], cv.COLOR_RGB2BGR))
    out.release()
    if len(set(map(tuple, coords))) < 10:
        raise ValueError("Frozen source track")
    print(np.min(coords, axis=0), np.max(coords, axis=0))
    Path("track.json").write_text(
        json.dumps(
            {
                "source": meta["analysis"]["source"],
                "first": FIRST,
                "track": coords,
                "sha256": digest("track.mkv"),
            }
        )
    )


if __name__ == "__main__":
    main()
