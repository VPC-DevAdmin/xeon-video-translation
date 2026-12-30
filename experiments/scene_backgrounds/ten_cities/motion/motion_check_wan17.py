"""Measure final decoded English masters in wan-b-17. Compare the same frames and patches."""

import csv
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from wan17_metrics import transitions

cv.setNumThreads(3)
paths = [
    Path("../wan-b-16/Budapest-16Mix-English.mp4"),
    Path("Budapest-17Mix-English.mp4"),
]
versions = ["16Mix", "17Mix"]
out = Path("motion")
out.mkdir(exist_ok=True)
boxes = {
    "upper_left": (192, 565, 223, 19),
    "left_gap": (304, 655, 57, 46),
    "right_gap": (1473, 650, 63, 39),
    "open_left": (182, 654, 60, 42),
    "open_right": (1380, 651, 49, 39),
    "upper_right": (1330, 562, 166, 16),
    "rail_left": (238, 611, 224, 24),
    "rail_right": (1521, 602, 208, 22),
    "iron": (56, 666, 64, 87),
    "stone": (239, 990, 225, 45),
    "palace": (32, 134, 481, 89),
    "bridge": (1670, 161, 154, 127),
    "left_path": (175, 559, 275, 43),
    "lower_path": (173, 656, 260, 51),
}
knit = {
    "knit": (696, 580, 88, 95),
    "sleeve": (555, 700, 60, 63),
    "right_wool": (1095, 508, 59, 40),
}


def project(x, y, t):
    p = t / 15
    z = 1.005 + 0.006 * p * p * (3 - 2 * p)
    dx = 1.62 * np.sin(0.55 * t) + 0.32 * np.sin(1.24 * t + 0.31)
    dy = 1.23 * np.sin(0.72 * t + 0.19) + 0.22 * np.sin(1.37 * t)
    r = z / (1 + 0.0011 * ((x / 1101) ** 2 + (y / 1101) ** 2))
    return np.float32(x * r + 959.5 + dx), np.float32(y * r + 539.5 + dy)


def grid(box):
    x, y, w, h = box
    yy, xx = np.indices((h, w), dtype="f")
    return xx + x - 959.5, yy + y - 539.5


coords = {k: grid(v) for k, v in boxes.items()}


def pct(x):
    return np.round(np.nanpercentile(x, [5, 50, 95]), 3).tolist()


def analyze(*, paths=paths, versions=versions, check_stills=True):
    frames = [cv.VideoCapture(str(p)) for p in paths]
    results = [[], []]
    prev = [{}, {}]
    old_gray = {}
    for n in range(360):
        t = n / 24
        grids = {k: project(*c, t) for k, c in coords.items()} if n >= 78 else {}
        for j, cap in enumerate(frames):
            ok, im = cap.read()
            assert ok and im.shape == (1080, 1920, 3)
            if check_stills and n in (36, 192, 300):
                assert np.array_equal(im, cv.imread(f"study/{versions[j]}-{n}.png"))
            d = {"frame": n, "seconds": round(t, 4)}
            small = cv.resize(im, (1600, 900), interpolation=cv.INTER_AREA).astype("f")
            grey = cv.cvtColor(small, cv.COLOR_BGR2GRAY)
            for label, side in [("left", 1), ("right", -1)]:
                m = transitions(grey, side, isolate_sleeve=True) if n >= 78 else {}
                d[label + "_rows"] = m.get("rows", 0)
                d[label + "_normal"] = m.get("normal", np.nan)
                for key in ("px", "mid_x"):
                    d[label + "_" + key] = m[key] if m.get("rows", 0) >= 15 else np.nan
            for k, (cx, cy, w, h) in knit.items():
                x, y, w, h = np.rint(np.float32([cx, cy, w, h]) * 1600 / 1920).astype(
                    int
                )
                u = grey[y - 12 : y + h + 12, x - 12 : x + w + 12]
                inside = np.s_[12:-12, 12:-12]
                hp = u - cv.GaussianBlur(u, (7, 7), 1)
                d[k + "_detail"] = hp[inside].std()
                d[k + "_y"] = u[inside].mean()
                if n:
                    # Both takes use the baseline backward flow. High-pass change
                    # includes sensor noise and reconstruction, not just shimmer.
                    if j == 0:
                        f = cv.calcOpticalFlowFarneback(
                            u, old_gray[k], None, 0.5, 3, 19, 3, 5, 1.1, 0
                        )
                        yy, xx = np.indices(u.shape, dtype="f")
                        old_gray[k + "_grid"] = (xx + f[..., 0], yy + f[..., 1])
                        old_gray[k + "_speed"] = np.median(
                            np.linalg.norm(f[inside], axis=2)
                        )
                    ref = cv.remap(prev[j][k], *old_gray[k + "_grid"], cv.INTER_LINEAR)
                    d[k + "_speed"] = old_gray[k + "_speed"]
                    d[k + "_delta"] = np.abs(hp - ref)[inside].mean()
                    d[k + "_corr"] = np.corrcoef(
                        hp[inside].ravel(), ref[inside].ravel()
                    )[0, 1]
                prev[j][k] = hp
                if j == 0:
                    old_gray[k] = u.copy()
            for k, xy in grids.items():
                bgr = cv.remap(im, *xy, cv.INTER_LINEAR).astype("f")
                patch = cv.cvtColor(bgr, cv.COLOR_BGR2GRAY)
                d[k + "_mean"] = patch.mean()
                if k in ("left_path", "lower_path"):
                    d[k + "_warm"] = (
                        100
                        * ((bgr[:, :, 2] - bgr[:, :, 0] > 24) & (patch > 125)).mean()
                    )
                if k in prev[j]:
                    d[k + "_mad"] = abs(patch - prev[j][k]).mean()
                    d[k + "_step"] = abs(patch.mean() - prev[j][k].mean())
                prev[j][k] = patch
            results[j].append(d)
    for cap in frames:
        assert not cap.read()[0]
        cap.release()
    # Compare only frames with a clear, high-contrast gap on both versions.
    for a, b in zip(*results, strict=True):
        for side in ("left", "right"):
            norm = side + "_normal"
            if not np.isfinite(a[norm] + b[norm]):
                a[norm] = b[norm] = np.nan
            if min(a[side + "_rows"], b[side + "_rows"]) < 15:
                for k in ("_px", "_mid_x"):
                    a[side + k] = b[side + k] = np.nan
    summary = {}
    for j, v in enumerate(versions):
        rows = results[j]
        with (out / (v + ".csv")).open("w") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[-1]))
            w.writeheader()
            w.writerows(rows)
        a = {k: np.array([r.get(k, np.nan) for r in rows]) for k in rows[-1]}
        stats = {k: pct(x) for k, x in a.items() if np.isfinite(x).any()}
        for k in [
            "left_normal",
            "right_normal",
            "left_px",
            "right_px",
            "knit_detail",
            "sleeve_detail",
            "right_wool_detail",
        ]:
            x = a[k]
            stats[k + "_sample_count"] = int(np.isfinite(x).sum())
            if np.isfinite(np.diff(x)).any():
                stats[k + "_step"] = pct(abs(np.diff(x)))
                stats[k + "_largest_step_at"] = round(
                    float(np.nanargmax(abs(np.diff(x))) + 1) / 24, 3
                )
            stats[k + "_gesture"] = (
                pct(x[288:322]) if np.isfinite(x[288:322]).any() else []
            )
        for k in ["left_gap", "right_gap", "upper_left", "upper_right"]:
            x = a[k + "_step"]
            idx = int(np.nanargmax(x))
            stats[k + "_largest"] = [round(idx / 24, 3), round(float(x[idx]), 3)]
        summary[v] = stats
    (out / "temporal.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    for k in summary[versions[1]]:
        if k.endswith(
            (
                "_px",
                "_px_step",
                "_px_sample_count",
                "_px_gesture",
                "_detail",
                "_detail_step",
                "_mad",
                "_corr",
                "_delta",
                "_largest",
                "_warm",
            )
        ):
            print(k, *(summary[v].get(k) for v in versions))


if __name__ == "__main__":
    analyze()
