"""Inspect the actual pecks and toe-offs as well as the matched-time comparison."""

import cv2 as cv
import numpy as np
from compare import OUTPUT, ROOT, detail, title, tracks
from cut import MARKS


def poses():
    _, boxes = tracks()
    rows = [
        (0, [16, 20, 21, 22, 30, 35, 45, 49]),
        (1, [121, 124, 125, 126, 130, 134, 141, 144]),
        (2, [79, 83, 88, 91, 92, 93, 94, 98]),
        (3, [166, 171, 174, 178, 182, 186, 190, 202]),
    ]
    departures = [
        (j, [mark[4] + i for i in (-2, -1, 0, 1, 2, 4, 8, 12)])
        for j, mark in enumerate(MARKS)
    ]
    chosen = {t for _, ts in rows + departures for t in ts}
    cap = cv.VideoCapture(str(OUTPUT))
    samples = {}
    for q in range(360):
        assert cap.grab()
        if q in chosen:
            samples[q] = cap.retrieve()[1]
    cap.release()
    for name, items in [("feeding", rows), ("launches", departures)]:
        grid = []
        for j, ts in items:
            cells = []
            for q in ts:
                patch = detail(samples[q], boxes[q, j], 134, 116)
                cells.append(
                    np.vstack(
                        [title(176, f"{q / 24:.2f} s"), cv.resize(patch, (176, 152))]
                    )
                )
            grid.append(np.hstack(cells))
        cv.imwrite(str(ROOT / (name + ".png")), np.vstack(grid))


if __name__ == "__main__":
    poses()
