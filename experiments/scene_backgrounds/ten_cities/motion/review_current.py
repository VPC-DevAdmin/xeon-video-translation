"""Budapest C/D comparison. Measure decoded 1080p after undoing the common camera move."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np

from review_v6 import frames, grid, movie, verify, water


def peak(score, x, y):
    # Subpixel parabola through the highest sample and its neighbours.
    def sub(line, i):
        if i == 0 or i == len(line) - 1:
            return float(i)
        a, b, c = line[i - 1 : i + 2]
        return i + 0.5 * (c - a) / max(2 * b - a - c, 1e-7)

    return [sub(score[y], x), sub(score[:, x], y)]


def shifts(data, stable=False):
    # One second of travel at every possible starting frame. Remove the
    # stationary reflection field before matching moving water. Average
    # stationary features over 0.5 seconds to suppress sensor noise.
    if stable:
        data = data.reshape(30, 12, *data.shape[1:]).mean(1)
    else:
        data = data - data.mean(0)
    lag = 2 if stable else 24
    pad = 6 if stable else 39
    estimates = []
    for f, g in zip(data[:-lag], data[lag:], strict=True):
        score = cv.matchTemplate(g, f[5:-5, pad:-pad], cv.TM_CCOEFF_NORMED)
        _, confidence, _, (x, y) = cv.minMaxLoc(score)
        dx, dy = peak(score, x, y)
        estimates.append([dx - pad, dy - 5, confidence])
    u, v, c = np.transpose(estimates)
    return {
        "dx": np.median(u),
        "dy": np.median(v),
        "max_abs_dy": abs(v).max(),
        "over_2px_vertical": int((abs(v) > 2).sum()),
        "dx_range": [u.min(), u.max()],
        "leftward": int((u < 0).sum()),
        "pairs": len(u),
        "correlation": np.median(c),
    }


def detail(clip):
    # Mean absolute residual from a 1.25 px Gaussian on every sixth frame.
    return np.mean(
        [abs(x - cv.GaussianBlur(x, (0, 0), 1.25)).mean() for x in clip[::6]]
    )


def evaluate(trial):
    verify(trial)
    path = movie(trial, "Budapest")
    result = water(path)
    steps = []
    for side, x, width in [("left", 166, 264), ("right", 1738, 157)]:
        # Exclude bow, stern, post mouldings, sleeves and far embankment.
        a = frames(path, (x, 600, width, 430))
        for band, start, end in [
            ("far", 621, 652),
            ("middle", 713, 765),
            ("near", 837, 890),
        ]:
            roi = a[:, start - 600 : end - 600]
            stats = shifts(roi)
            # Report both raw peaks and a second estimate that reduces
            # isolated glints. No temporal filtering is applied to delivery.
            windows = np.lib.stride_tricks.sliding_window_view(roi, 5, axis=0)
            stats["five_frame_estimate"] = shifts(windows.mean(axis=-1))
            change = abs(np.diff(roi, axis=0)).mean((1, 2))
            steps.append(change)
            stats.update(mad=np.median(change), fine=detail(roi))
            result[side + "_" + band] = stats
        result[side + "_rail"] = np.mean(
            [detail(a[:, y - 18 : y + 18]) for y in (77, 205)]
        )
        result[side + "_kerb"] = shifts(a[:, 343:425], True)
    result["all_water_mad"] = np.median(np.mean(steps, 0))
    result["bank"] = shifts(frames(path, (104, 438, 295, 54)), True)
    Path(trial, "current.json").write_text(json.dumps(result, default=float, indent=2))
    print(trial, result["edge_px"], result["all_water_mad"], flush=True)
    for side in ("left", "right"):
        print(side, "rail", result[side + "_rail"])
        for zone in ("far", "middle", "near"):
            r = result[side + "_" + zone]
            print(
                zone,
                r["leftward"],
                np.round(
                    [
                        r[k]
                        for k in (
                            "dx",
                            "dy",
                            "max_abs_dy",
                            "correlation",
                            "mad",
                            "fine",
                        )
                    ],
                    3,
                ),
            )
    return result


if __name__ == "__main__":
    for trial in sys.argv[1:]:
        if trial in ("grid", "final"):
            key2 = "D2" if trial == "final" else "D"
            grid(
                "current" if trial == "grid" else "danube-current",
                [
                    (
                        key,
                        "Budapest",
                        f"crop=704:396:{x}:566,",
                        f"V6{key}   /   {side} rail",
                    )
                    for x, side in ((0, "Left"), (1216, "Right"))
                    for key in ("C", key2)
                ],
            )
        else:
            evaluate(trial)
