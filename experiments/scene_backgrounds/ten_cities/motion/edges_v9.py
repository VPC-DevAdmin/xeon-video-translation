"""Native 1080p edge-spread checks on high-contrast parts of the locked shot."""

import json
from pathlib import Path

import cv2 as cv
import numpy as np


def spread(a, radius=9):
    # Fit the central edge of a local profile between neighboring plateaus.
    v = np.median(a, axis=0)
    i = 10 + np.argmax(abs(v[12:-8] - v[8:-12]))
    i = int(np.clip(i, radius, len(v) - 1 - radius))
    p = v[i - radius : i + radius + 1]
    lo, hi = np.median(p[:3]), np.median(p[-3:])
    if abs(hi - lo) < 18:
        return np.nan
    q = (p - lo) / (hi - lo)
    if q[radius] < 0.18 or q[radius] > 0.82 or abs(q[:3].mean() - q[-3:].mean()) < 0.75:
        return np.nan
    z = np.maximum.accumulate(q)
    return np.diff(np.interp([0.1, 0.9], z, np.arange(len(z))))[0]


def sample(im, n):
    post = []
    for x, y in [(132, 759), (232, 759), (1616, 705), (1671, 705)]:
        post.append(spread(im[y : y + 44, x - 18 : x + 19]))
    top = []
    track = []
    for x in (42, 325, 360, 457, 1460, 1510, 1760, 1830):
        for v, dest in [(584, top), (610, top), (765, track), (812, track)]:
            y = round(509 + (v - 443) * (1920 / 1672) * (1 - (x - 960) / 4612))
            dest.append(spread(im[y - 17 : y + 18, x - 6 : x + 7].T))
    far = []
    for x in (101, 280, 412, 1362, 1440, 1512, 1581):
        y = round(509 + 120 * (1 - (x - 960) / 4612))
        far.append(spread(im[y - 9 : y + 10, x - 18 : x + 19]))
    boat = []
    y = round(
        547
        + 1.148
        * (0.12 * n / 24 + 1.28 * np.sin(2.1 * n / 24) + 0.42 * np.cos(3.7 * n / 24))
    )
    for offset in [99, 145, 200, 240, 273, 292]:
        x = round(offset + 25.7 * 1920 / 1672 * n / 24)
        if x < 513:
            boat.append(spread(im[y - 17 : y + 18, x - 6 : x + 7].T))
    city = [spread(im[88:98, x - 21 : x + 22], radius=16) for x in (192, 264)]
    return {
        "city": city,
        "left": post[:2],
        "right": post[2:],
        "top": top,
        "track": track,
        "far": far,
        "boat": boat,
    }


def check(path):
    from review import camera

    cap = cv.VideoCapture(str(path))
    assert cap.isOpened()
    edges = {}
    for n in range(360):
        assert cap.grab()
        if n % 12:
            continue
        ok, image = cap.retrieve()
        assert ok
        z, dx, dy = camera(((2 * n + 1) * 25 // 48) / 25)
        m = cv.getRotationMatrix2D((959.5, 539.5), 0, z)
        m[:, 2] += [dx, dy]
        gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY).astype("f")
        aligned = cv.warpAffine(
            gray, m, (1920, 1080), flags=cv.INTER_CUBIC | cv.WARP_INVERSE_MAP
        )
        for key, values in sample(aligned, n).items():
            edges.setdefault(key, []).extend(values)
    cap.release()
    return {
        key: {
            "median_px": round(float(np.nanmedian(a)), 2),
            "quartiles_px": np.nanpercentile(a, [25, 75]).round(2).tolist(),
            "samples": int(np.isfinite(a).sum()),
        }
        for key, a in edges.items()
    }


if __name__ == "__main__":
    results = {
        key: check(Path(directory) / "Budapest-English.mp4")
        for key, directory in [("V8Mix", "../v8/mix"), ("V9", ".")]
    }
    d = np.loadtxt("focus.csv", delimiter=",")
    assert d.shape == (375, 2)
    results["V8D_fraction_range"] = [
        float(f(d[:, 1] / d[:, 0])) for f in (np.min, np.max)
    ]
    Path("edges.json").write_text(json.dumps(results, indent=2))
    print(results)
