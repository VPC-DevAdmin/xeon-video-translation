"""Camera-compensated D5/D6 checks on the actual 1080p English deliveries."""

import json
from pathlib import Path

import cv2 as cv
import numpy as np

from review_reflections import width
from review_v6 import camera, grid, movie, verify


def analyse(key):
    verify(key)
    cap = cv.VideoCapture(movie(key, "Budapest"))
    bands = {"far": [], "mid": [], "near": []}
    windows, wake, lamp, pier = [], [], [], []
    for n in range(360):
        ok, frame = cap.read()
        assert ok
        zoom, dx, dy = camera(int((n + 0.5) * 25 / 24) / 25)
        matrix = cv.getRotationMatrix2D((959.5, 539.5), 0, zoom)
        matrix[:, 2] += [dx, dy]
        matrix[:, 2] += matrix[:, :2] @ np.float64([0, 560])
        strip = cv.warpAffine(
            frame, matrix, (1920, 340), flags=cv.INTER_CUBIC | cv.WARP_INVERSE_MAP
        )
        lum = cv.cvtColor(strip, cv.COLOR_BGR2GRAY).astype("f")
        warmth = strip[:, :, 2].astype("f") - strip[:, :, 0]
        # Match the original sampling rectangles. Measure across and along
        # each crest after removing the stationary component at each pixel.
        for name, y1, y2 in [("far", 621, 652), ("mid", 713, 765), ("near", 837, 890)]:
            bands[name].append(lum[y1 - 560 : y2 - 560, 166:430].copy())
        if 120 <= n < 300:
            stern = round((37 + 25.7 * n / 24) * 1920 / 1672)
            wake.append(lum[21:43, stern - 100 : stern - 16].copy())
            windows.append(warmth[23:40, stern + 52 : stern + 174].mean())
        lamp.append(warmth[23:46, 287:302].mean())
        pier.append(lum[38:60, 1640:1750].copy())
    cap.release()
    result = {}
    for name, band in bands.items():
        a = np.stack(band)
        moving = a - a.mean(0)
        w = width(moving)
        h = width(moving.transpose(0, 2, 1))
        result[name] = {"width": w, "height": h, "aspect": h / w, "rms": moving.std()}
    result.update(
        window_red_minus_blue=np.mean(windows),
        stern_relative_frame_delta=np.abs(np.diff(wake, axis=0)).mean(),
        pier_max_row_step=np.abs(np.diff(np.mean(pier, axis=0), axis=0)).max(),
        lamp_red_minus_blue_exposed=np.mean(lamp[252:]),
        lamp_red_minus_blue_occluded=np.mean(lamp[36:85]),
    )
    print(key, json.dumps(result, default=float, indent=2), flush=True)
    Path(key, "boat-checks.json").write_text(
        json.dumps(result, indent=2, default=float)
    )


if __name__ == "__main__":
    for trial in ("D5", "D6"):
        analyse(trial)
    grid(
        "danube-boat",
        [
            (key, "Budapest", crop, "V6" + key + "   /   " + title)
            for crop, title in [
                ("", "Budapest"),
                ("crop=640:360:0:410,", "Boat and river"),
            ]
            for key in ("D5", "D6")
        ],
    )
