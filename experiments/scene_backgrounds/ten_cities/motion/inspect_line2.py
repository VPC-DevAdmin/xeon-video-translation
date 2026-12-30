"""Inspect raw telemetry in the model's 832 x 480 grid, ahead of masking."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np


def decode(name):
    cap = cv.VideoCapture(str(name) + "-a.mp4")
    assert cap.isOpened() and cap.get(cv.CAP_PROP_FPS) == 24
    frames = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        frames.append(bgr)
    cap.release()
    assert len(frames) == json.loads(Path(str(name) + ".json").read_text())["frames"]
    return np.stack(frames)


def first_yellow(im):
    b, g, r = cv.split(im[294:340].astype("f"))
    col = ((r - b > 37) & (g - b > 12) & (r > 61) & (g < 176)).mean(0)
    a = np.flatnonzero(np.convolve(col, np.ones(7) / 7, mode="same") > 0.52)
    return a[0] if len(a) else 832


def steps(seq):
    # Track the movement of window frames, not the reflected scene.
    rows = []
    prev = None
    for i, im in enumerate(seq):
        tail = first_yellow(im)
        gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
        steps = []
        if prev is not None:
            for x in range(60, 735, 80):
                if x < tail + 26:
                    continue
                a = prev[138:267, x : x + 64]
                if a.std() < 12:
                    continue
                ret = cv.matchTemplate(
                    gray[132:273, x - 28 : x + 124], a, cv.TM_CCOEFF_NORMED
                )
                _, score, _, (dx, _dy) = cv.minMaxLoc(ret)
                if score > 0.76 and 0 < dx < 88:
                    steps.append(dx - 28)
        rows.append([i, tail, len(steps), np.median(steps) if steps else np.nan])
        prev = gray
    return np.array(rows)


def inspect(keys):
    cv.setNumThreads(2)
    sheets = []
    for key in keys:
        seq = decode(key)
        a = steps(seq)
        print(
            key,
            "x",
            a[::6, 1].astype(int),
            "step chunks",
            [
                round(float(np.nanmedian(q)), 1) if np.isfinite(q).any() else "-"
                for q in np.array_split(a[:, 3], 8)
            ],
        )
        np.savetxt(
            key + "-tracking.csv", a, delimiter=",", header="frame,tail,windows,step"
        )
        sheet = []
        for i in np.rint(np.linspace(0, len(seq) - 1, 9)).astype(int):
            thumb = cv.resize(seq[i], (328, 190), interpolation=cv.INTER_AREA)
            cv.putText(
                thumb,
                key + " " + str(i),
                (5, 183),
                cv.FONT_HERSHEY_SIMPLEX,
                0.46,
                (255, 255, 255),
                1,
                cv.LINE_AA,
            )
            sheet.append(thumb)
        sheets.append(np.vstack(sheet))
    cv.imwrite(
        "raw-" + keys[0] + ".jpg", np.hstack(sheets), [cv.IMWRITE_JPEG_QUALITY, 94]
    )


if __name__ == "__main__":
    inspect(sys.argv[1:])
