"""Check track continuity on the encoded 1080p delivery, from the V9b folder."""

import json
from pathlib import Path

import cv2 as cv
import numpy as np

from edges_v9 import check
from review import camera
from review_v9 import compare


def continuity(path):
    # Four 11-pixel strips on each side of a post, two near the iron and
    # two further along the same rail. Measure the steepest 4 px luma drop
    # on the bright tram rail. A sharpening window raises only the near pair.
    probes = {
        "left_outer": [107, 119, 40, 68],
        "left_inner": [248, 260, 302, 336],
        "right_inner": [1588, 1600, 1540, 1572],
        "right_outer": [1688, 1700, 1738, 1770],
    }
    x = np.array(list(probes.values()), dtype="f").reshape(-1, 1, 1)
    x = x + np.arange(-5, 6, dtype="f")
    y = 509 + (673 - 443) * (1920 / 1672) * (1 - (x - 960) / 4612)
    y = y + np.arange(-10, 14, dtype="f")[None, :, None]
    x = np.broadcast_to(x, y.shape)
    cap = cv.VideoCapture(str(path))
    result = []
    for n in range(360):
        ok, frame = cap.read()
        assert ok, n
        z, dx, dy = camera(((2 * n + 1) * 25 // 48) / 25)
        u = (x - 959.5) * z + 959.5 + dx
        v = (y - 539.5) * z + 539.5 + dy
        sample = cv.remap(frame, u.reshape(-1, 11), v.reshape(-1, 11), cv.INTER_LINEAR)
        profile = cv.cvtColor(sample, cv.COLOR_BGR2GRAY).mean(1).reshape(-1, 24)
        contrast = (profile[:, :-4] - profile[:, 4:]).max(1).reshape(-1, 4)
        result.append(contrast[:, :2].mean(1) / contrast[:, 2:].mean(1))
    cap.release()
    return {
        k: np.percentile(a, [5, 50, 95]).round(3).tolist()
        for k, a in zip(probes, np.array(result).T)
    }


if __name__ == "__main__":
    path = Path("Budapest-English.mp4")
    ratios = {
        k: continuity(p) for k, p in (("V9", Path("../v9") / path), ("V9b", path))
    }
    print(ratios, flush=True)
    edges = check(path)
    print({k: v["median_px"] for k, v in edges.items()})
    hand = np.loadtxt("focus.csv", delimiter=",")
    np.testing.assert_allclose(
        hand, np.loadtxt("../v9/focus.csv", delimiter=","), rtol=1e-4
    )
    Path("focus-review.json").write_text(
        json.dumps(
            {"adjacent_to_open_p05_p50_p95": ratios, "edge_spread": edges}, indent=2
        )
    )
    for low, _, high in ratios["V9b"].values():
        assert low > 0.8 and high < 1.2, (low, high)
    compare(continuous=True)
