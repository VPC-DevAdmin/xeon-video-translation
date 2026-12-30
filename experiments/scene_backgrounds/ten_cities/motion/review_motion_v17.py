"""Deliver and check V17 against the existing English V16 master."""

import json
import subprocess as sp
from pathlib import Path

import cv2 as cv
import numpy as np

from review import FF, camera
from review_motion_v15 import OUTPUT, deliver, frame, label, review
from review_motion_v16 import inspect


def river(path):
    # A waterline strip beneath the vessel and a separate camera-corrected
    # open river patch at frame right, above the row of finials.
    cap = cv.VideoCapture(str(path))
    samples, clear = [], []
    for n in range(360):
        ok, f = cap.read()
        assert ok
        if 96 <= n < 216:
            samples.append(frame(f, n)[145:154, 173:536].astype("f"))
            z, dx, dy = camera(((2 * n + 1) * 25 // 48) / 25)
            x, y = 1365, 573
            mat = np.float32(
                [
                    [z, 0, 959.5 + dx + (x - 959.5) * z],
                    [0, z, 539.5 + dy + (y - 539.5) * z],
                ]
            )
            clear.append(
                cv.warpAffine(
                    f, mat, (165, 11), flags=cv.INTER_CUBIC | cv.WARP_INVERSE_MAP
                )
            )
    cap.release()
    result = {}
    for key, values in (("hull", samples), ("open", clear)):
        series = np.stack(values) @ np.float32([0.114, 0.587, 0.299])
        result[key] = float(np.median(abs(series[6:] - series[:-6])))
    return result


if __name__ == "__main__":
    old = Path("../v16-motion")
    deliver(old, "V17")
    review(old / OUTPUT, ("V16", "V17"), max_travel=2.4)
    views = []
    data = {}
    for version, path in (("V16", old / OUTPUT), ("V17", OUTPUT)):
        data[version], image = inspect(path)
        data[version]["waterline_quarter_second_median_change"] = river(path)
        views.extend(
            [
                label(version + "    /    Cabin aligned, 3 to 9 seconds averaged", 920),
                image,
            ]
        )
    cv.imwrite("aligned.png", np.vstack(views))
    Path("waterline.json").write_text(json.dumps(data, indent=2))
    print(data)
    sp.run(
        FF
        + [
            "-i",
            "Ferry-closeup.mp4",
            "-ss",
            "4",
            "-t",
            "5",
            "-an",
            "-c:v",
            "libx264",
            "-crf",
            "12",
            "-preset",
            "veryfast",
            "-movflags",
            "+faststart",
            "Ferry-4-9s.mp4",
        ],
        check=True,
    )
