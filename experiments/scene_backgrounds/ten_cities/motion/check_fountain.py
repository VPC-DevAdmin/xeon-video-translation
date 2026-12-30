"""Inspect generated water and cut transitions before submitting the presenter."""

import json

import cv2 as cv
import numpy as np

from fountain import STARTS, Fountain


def inspect():
    water = Fountain()
    heights = []
    montage = []
    for take in water.frames:
        tests = []
        for image in take:
            z = np.where((image[8:90, 71:110, 1] > 137).sum(1) >= 5)[0]
            tests.append(int(z.min() + 8) if len(z) else 99)
        heights.append(np.percentile(tests, [0, 10, 50, 90, 100]).tolist())
        montage.append(np.hstack([take[k][:, :, ::-1] for k in (0, 24, 49, 74, 98)]))
    cv.imwrite("takes.png", np.vstack(montage).clip(0, 255).astype("uint8"))
    base = cv.imread("bowl.png")[:, :, ::-1].astype("f")
    canvas = np.zeros((592, 224, 3), "f")
    frames = []
    for i in range(360):
        canvas[396:592] = base
        water.draw(canvas, i)
        frames.append(canvas[396:592].copy())
    a = np.stack(frames)
    delta = np.diff(a, axis=0)
    assert np.all(a[:, 11:78, 162:213] == base[11:78, 162:213])
    changes = np.sqrt(np.mean(delta[:, 30:171, :174] ** 2, axis=(1, 2, 3)))
    report = {
        "tip_rows": heights,
        "step_median": float(np.median(changes)),
        "step_peak": float(changes.max()),
        "transition_peaks": [float(changes[k - 1 : k + 13].max()) for k in STARTS[1:]],
    }
    print(report)
    with open("insert.json", "w") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    inspect()
