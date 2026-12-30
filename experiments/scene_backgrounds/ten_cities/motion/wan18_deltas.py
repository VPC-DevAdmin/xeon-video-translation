"""Measure native RGB changes against 17Mix at fixed 1080p positions."""

import csv

import cv2 as cv
import numpy as np


def measure_changes(p):
    rois = {
        "brow": (880, 170, 45, 36),
        "face": (855, 188, 103, 166),
        "chest": (700, 557, 143, 137),
        "hand": (799, 841, 184, 116),
        "bridge": (1450, 180, 380, 261),
        "water": (1400, 645, 365, 60),
        "ledge": (1220, 1005, 60, 30),
        "roof": (659, 68, 122, 26),
        "bank": (650, 157, 119, 204),
    }
    rows = []
    for n in (36, 192, 300):
        orig = cv.imread(str(p / f"17Mix-{n}.png"))
        diff = {}
        for key in ("18A", "18B", "18C", "18D", "18Mix", "Off"):
            im = cv.imread(str(p / f"{key}-{n}.png"))
            d = im.astype("f") - orig
            diff[key] = d
            for region, (x, y, w, h) in rois.items():
                a = d[y : y + h, x : x + w]
                v = cv.cvtColor(a, cv.COLOR_BGR2GRAY)
                rows.append(
                    [
                        n,
                        key,
                        region,
                        *[
                            round(float(z), 4)
                            for z in [
                                *a.mean((0, 1))[::-1],
                                v.mean(),
                                np.sqrt((v**2).mean()),
                                np.mean(np.max(abs(a), 2) > 0) * 100,
                                abs(a).max(),
                            ]
                        ],
                    ]
                )
        np.testing.assert_array_equal(diff["18Mix"], diff["18A"] + diff["18C"])
    with open(p / "deltas.csv", "w") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "frame",
                "trial",
                "region",
                "R",
                "G",
                "B",
                "luma",
                "rms",
                "changed_percent",
                "max_channel_change",
            ]
        )
        writer.writerows(rows)
