"""Produce contact sheets at native frame cadence before cutting in a Wan take."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np

ROOT = Path("v18/wan")


def bounds(image):
    b, g, r = cv.split(image.astype(np.int16))
    region = (g - np.maximum(b, r) < 65).astype(np.uint8)
    stats = cv.connectedComponentsWithStats(region)[2][1:]
    return max(stats, key=lambda s: s[4], default=[0] * 5)


def frames(name):
    spec = json.loads((ROOT / f"{name}.json").read_text())
    cap = cv.VideoCapture(str(ROOT / f"{name}-a.mp4"))
    assert cap.get(cv.CAP_PROP_FPS) == 24, name
    assert cap.get(cv.CAP_PROP_FRAME_COUNT) == spec["frames"], name
    for n in range(spec["frames"]):
        ok, im = cap.read()
        assert ok and im.shape[:2] == (spec["height"], spec["width"]), name
        yield im
    cap.release()


def review(name):
    table, tiles = [], []
    for i, im in enumerate(frames(name)):
        x, y, w, h, area = bounds(im)
        table.append((i, x, y, w, h, area))
        cx, cy = x + w / 2, y + h / 2
        # Fixed scale to reveal any growth and collapse throughout the take.
        size = (680, 600) if name.startswith("fly") else (540, 360)
        tile = cv.getRectSubPix(im, size, (cx, cy))
        tile = cv.resize(
            tile,
            (160, 140 if name.startswith("fly") else 106),
            interpolation=cv.INTER_AREA,
        )
        cv.putText(tile, str(i), (3, 15), 0, 0.45, (0, 0, 0), 1, cv.LINE_AA)
        tiles.append(tile)
    cols = 7 if len(tiles) == 49 else 8
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tile))
    sheet = np.vstack(
        [np.hstack(tiles[i : i + cols]) for i in range(0, len(tiles), cols)]
    )
    assert cv.imwrite(f"v18/{name}.jpg", sheet)
    np.savetxt(f"v18/{name}.csv", table, fmt="%d", delimiter=",")
    print(name, len(table), np.min(table, axis=0)[3:], np.max(table, axis=0)[3:])


if __name__ == "__main__":
    for name in sys.argv[1:] or sorted(p.stem[:-2] for p in ROOT.glob("*-a.mp4")):
        review(name)
