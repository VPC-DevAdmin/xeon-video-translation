"""Decoded time-series checks and magnified change maps for Wan 05."""

import json
from pathlib import Path

import cv2 as cv
import numpy as np

from review_wan05 import FILES, TESTS, label, writer


def registration(g, ref, x, y, w, h):
    a = cv.matchTemplate(
        g[y - 14 : y + h + 14, x - 14 : x + w + 14],
        ref[y : y + h, x : x + w],
        cv.TM_CCOEFF_NORMED,
    )
    _, q, _, (u, v) = cv.minMaxLoc(a)
    assert 0 < u < 28 and 0 < v < 28

    def fit(line):
        l, c, r = map(float, line)
        return (l - r) * 0.5 / (l - 2 * c + r + 1e-8)

    return [u - 14 + fit(a[v, u - 1 : u + 2]), v - 14 + fit(a[v - 1 : v + 2, u]), q]


def main():
    cv.setNumThreads(2)
    caps = [
        cv.VideoCapture(str(f), cv.CAP_FFMPEG, [cv.CAP_PROP_N_THREADS, 2])
        for f in FILES
    ]
    movie = writer("Changes", 1600, 900)
    sample = []
    tracks = []
    for n in range(360):
        a = [cap.read()[1] for cap in caps]
        if n >= 84:
            g = [cv.cvtColor(f, cv.COLOR_BGR2GRAY) for f in a]
            if n == 84:
                ref = g
            tracks.append(
                [
                    [
                        registration(f, r, *box)
                        for box in [
                            (30, 486, 116, 332),
                            (1760, 480, 130, 330),
                            (1560, 160, 300, 220),
                        ]
                    ]
                    for f, r in zip(g, ref, strict=True)
                ]
            )
        panel = np.full((900, 1600, 3), 23, "uint8")
        if n < 84:
            zones = [
                (2, 0, 0, 465, "05B    Metal"),
                (3, 0, 0, 825, "05C    Stone and rail bed"),
                (4, 0, 0, 322, "05D    Windows"),
            ]
        else:
            zones = [
                (5, 0, 0, 51, "05E    Fixed lights"),
                (6, 5, 0, 51, "05F    Airlight"),
                (7, 6, 0, 335, "05G    Passing vehicle light"),
            ]
        row = []
        for i, (k, b, x, y, title) in enumerate(zones):
            # Native pixels, second panel shows signed luma change on mid-grey.
            patch = np.s_[y : y + 255, x : x + 800]
            actual = a[k][patch]
            d = cv.GaussianBlur(
                cv.subtract(actual, a[b][patch], dtype=cv.CV_32F), (0, 0), 3
            )
            lum = cv.cvtColor(d, cv.COLOR_BGR2GRAY)
            row.extend(
                [float(lum.min()), float(lum.max()), float(np.percentile(abs(lum), 99))]
            )
            top = i * 300
            label(panel, title, 16, top + 30)
            label(
                panel,
                "Change vs "
                + ("03" if b == 0 else "05" + TESTS[b])
                + "    /    8x gain",
                815,
                top + 30,
            )
            panel[top + 40 : top + 295, :800] = actual
            panel[top + 40 : top + 295, 800:] = (
                np.rint(128 + 8 * d).clip(0, 255).astype("uint8")
            )
        sample.append(row)
        movie.stdin.write(panel.tobytes())
    movie.stdin.close()
    assert movie.wait() == 0
    np.savetxt("changes.csv", sample, delimiter=",", fmt="%.3f")
    result = {}
    for k, group in zip(TESTS, np.array(tracks).transpose(1, 0, 2, 3), strict=True):
        result[k] = {
            "max_step_px": np.linalg.norm(np.diff(group[:, :, :2], axis=0), axis=2)
            .max(0)
            .round(4)
            .tolist(),
            "min_match": group[:, :, 2].min(0).round(5).tolist(),
        }
    print(result)
    Path("registration.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
