"""Measure fountain crest stability after undoing the shared camera motion."""

import json

import cv2 as cv
import numpy as np

from review import camera


def run(path):
    top = []
    cap = cv.VideoCapture(path)
    for n in range(360):
        ok, im = cap.read()
        assert ok
        y = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
        zoom, dx, dy = camera(int((n + 0.5) * 25 / 24) / 25)
        p = cv.getRotationMatrix2D((959.5, 539.5), 0, zoom)
        p[:, 2] += [dx, dy]
        p[:, 2] += p[:, :2] @ np.float64([85, 465])
        u = cv.warpAffine(y, p, (36, 105), flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP)
        band = np.mean(u[:, 7:29], axis=1)
        i = np.flatnonzero(band > 124)[0]
        assert 0 < i < 64
        top.append(float(465 + i - 1 + (124 - band[i - 1]) / (band[i] - band[i - 1])))
    cap.release()
    return {
        "average_y": np.mean(top),
        "sd_px": np.std(top),
        "p05_to_p95_px": np.percentile(top, 95) - np.percentile(top, 5),
        "peak_step_px": np.max(np.abs(np.diff(top))),
    }


if __name__ == "__main__":
    data = [run(prefix + "Trafalgar-English.mp4") for prefix in ("../", "")]
    print(data)
    with open("plume.json", "w") as f:
        json.dump(data, f, indent=2)
