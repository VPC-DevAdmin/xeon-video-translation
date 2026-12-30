"""Measure the longitudinal travel of windows and the leading cab in a Wan take."""

import sys
import cv2 as cv
import numpy as np


def measure(name):
    cap = cv.VideoCapture(name + "-a.mp4")
    prev = None
    a = []
    while True:
        ok, m = cap.read()
        if not ok:
            break
        b, g, r = cv.split(m.astype("f"))
        z = np.where(((r - b > 50) & (g - b > 15) & (r > 80))[290:345].mean(0) > 0.55)[
            0
        ]
        gray = cv.cvtColor(m, cv.COLOR_BGR2GRAY)
        steps = []
        if prev is not None:
            for x in range(3, 700, 35):
                rect = prev[135:268, x : x + 69]
                if rect.std() < 10:
                    continue
                start = max(0, x - 25)
                _, q, _, (j, k) = cv.minMaxLoc(
                    cv.matchTemplate(
                        gray[128:275, start : x + 229], rect, cv.TM_CCOEFF_NORMED
                    )
                )
                if q > 0.67:
                    steps.append((j + start - x, k - 7))
        a.append(
            (
                len(a),
                z[-1] if len(z) else 0,
                len(steps),
                *(np.median(steps, axis=0) if steps else [0, 0]),
            )
        )
        prev = gray
    p = np.array(a)
    print(
        name,
        "nose",
        p[:24, 1].astype(int),
        "lateral",
        p[:, 3],
        "dy",
        p[:, 4],
        "total",
        p[:, 3].sum(),
    )
    np.savetxt(name + "-travel.csv", p, delimiter=",", fmt="%.2f")


if __name__ == "__main__":
    for name in sys.argv[1:]:
        measure(name)
