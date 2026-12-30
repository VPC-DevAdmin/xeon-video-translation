"""Scale, shape change and reflected colour on the Budapest delivery."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np

from review_current import shifts
from review_glimmer import power
from review_v6 import camera, grid, movie, verify

BANDS = {"far": (621, 652), "middle": (713, 765), "near": (837, 890)}


def width(a):
    # Half-correlation distance in horizontal pixels, with static reflections
    # removed. Use a fixed set of frames and interpolate the first crossing.
    a = a[::4]
    prev = 1.0
    for offset in range(1, 60):
        l, r = a[:, :, :-offset], a[:, :, offset:]
        score = (l * r).mean() / np.sqrt((l * l).mean() * (r * r).mean())
        if score <= 0.5:
            return float(offset - 1 + (prev - 0.5) / (prev - score))
        prev = score
    raise ValueError("No crossing")


def track(a, y0):
    # Compare the same patch travelling downriver for eight frames at 24 Hz.
    lag = 8
    h, w = a.shape[1:]
    y, x = np.mgrid[:h, 10:w].astype("f")
    speed = np.interp(
        (y + y0) * 941 / 1080, [490, 556, 648, 748, 805], [5, 6, 12, 25, 26]
    ).astype("f")
    u = a[:-lag, :, 10:]
    v = np.stack([cv.remap(f, x - speed / 3, y, cv.INTER_LINEAR) for f in a[lag:]])
    return float((u * v).mean() / np.sqrt((u * u).mean() * (v * v).mean()))


def analyse(key):
    verify(key)
    cap = cv.VideoCapture(movie(key, "Budapest"))
    strips = {"left": [], "right": []}
    for n in range(360):
        ok, f = cap.read()
        assert ok
        z, dx, dy = camera(int((n + 0.5) * 25 / 24) / 25)
        for side, x, w in [("left", 166, 264), ("right", 1738, 157)]:
            m = cv.getRotationMatrix2D((959.5, 539.5), 0, z)
            m[:, 2] += [dx, dy] + m[:, :2] @ np.float64([x, 600])
            strips[side].append(
                cv.warpAffine(
                    f, m, (w, 300), flags=cv.INTER_CUBIC | cv.WARP_INVERSE_MAP
                )
            )
    cap.release()
    stats = {}
    for side, stack in strips.items():
        a = np.float32(stack)
        y = np.stack([cv.cvtColor(f, cv.COLOR_BGR2GRAY) for f in a])
        offset = 0 if side == "left" else -5
        beside = np.concatenate(
            [
                y[:, i + d + offset : i + d + offset + 10]
                for i in (78, 206)
                for d in (-25, 15)
            ],
            1,
        )
        result = {"beside_rail": power(beside)}
        for band, (top, bottom) in BANDS.items():
            s = slice(top - 600, bottom - 600)
            water = y[:, s]
            moving = water - water.mean(0)
            colour = a[:, s]
            # Evaluate redness in camera RGB. Avoid counting neutral noise.
            warm = (colour[..., 2] - colour[..., 0]) > 5
            result[band] = {
                "luma": float(water.mean()),
                "red_over_blue_by_5": float(warm.mean()),
                "width": width(moving),
                "match_8f": track(moving, top),
                "flow": shifts(water),
            }
        result["size_ratio"] = result["near"]["width"] / result["far"]["width"]
        stats[side] = result
        print(key, side, round(result["size_ratio"], 2), "near/far", flush=True)
        for band in BANDS:
            z = result[band]
            print(
                band,
                np.round(
                    [z[k] for k in ("width", "luma", "red_over_blue_by_5", "match_8f")]
                    + [z["flow"]["dx"]],
                    3,
                ),
            )
    Path(key, "reflections.json").write_text(json.dumps(stats, default=float, indent=2))


if __name__ == "__main__":
    for trial in sys.argv[1:]:
        if trial == "grid":
            grid(
                "danube-depth",
                [
                    (v, "Budapest", crop, "V6" + v + "   /   " + title)
                    for crop, title in [
                        ("", "Budapest"),
                        ("crop=640:360:0:566,", "Castle reflections"),
                    ]
                    for v in ("D4", "D5")
                ],
            )
        else:
            analyse(trial)
