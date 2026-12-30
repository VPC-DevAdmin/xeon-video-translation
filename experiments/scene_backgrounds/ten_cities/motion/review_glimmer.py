"""Measure fast luma fluctuations separately from the passing Danube waves."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np

from review_v6 import frames, grid, movie, verify


def power(clip):
    # Hann taper suppresses leakage at the ends of the 15 s clip. Return RMS
    # in luma levels, including the sensor grain visible in static regions.
    n = len(clip)
    window = np.hanning(n).astype("f")
    signal = (clip - clip.mean(axis=0)) * window[:, None, None]
    spectrum = np.mean(abs(np.fft.rfft(signal, axis=0)) ** 2, axis=(1, 2))
    spectrum[1:-1] *= 2
    spectrum /= n * (window**2).sum()
    freq = np.fft.rfftfreq(n, 1 / 24)
    return {
        "fast_rms": float(np.sqrt(spectrum[freq >= 4].sum())),
        "slow_rms": float(np.sqrt(spectrum[(freq >= 0.2) & (freq < 2)].sum())),
    }


def follow(clip, top):
    """Compare texture along a D2 streamline after removing fixed reflections."""
    data = clip - clip.mean(axis=0)
    h, w = data.shape[1:]
    yy, xx = np.mgrid[:h, : w - 56].astype("f")
    speed = np.interp(
        (yy + top) * 941 / 1080, [490, 556, 648, 748, 805], [5, 6, 12, 25, 26]
    ).astype("f")
    stats = {}
    for lag in (6, 24, 48):
        x = xx + 56 - speed * (lag / 24)
        dest = np.stack([cv.remap(f, x, yy, cv.INTER_LINEAR) for f in data[lag:]])
        ref = data[:-lag, :, 56:]
        stats[str(lag / 24)] = float(
            np.mean(dest * ref) / np.sqrt(np.mean(dest**2) * np.mean(ref**2))
        )
    return stats


def evaluate(trial):
    verify(trial)
    file = movie(trial, "Budapest")
    result = {}
    exposure = []
    for side, x, width in (("left", 166, 264), ("right", 1738, 157)):
        a = frames(file, (x, 600, width, 430))
        # The two bars climb several pixels toward image right. Sample water
        # just outside the soft transition on the two sides of each bar.
        offset = 0 if side == "left" else -5
        adjacent = np.concatenate(
            [
                a[:, bar + offset + d : bar + offset + d + 10]
                for bar in (78, 206)
                for d in (-25, 15)
            ],
            axis=1,
        )
        rows = [(621, 652), (713, 765), (837, 890)]
        zones = [a[:, lo - 600 : hi - 600] for lo, hi in rows]
        exposure.extend(z.mean((1, 2)) for z in zones)
        result[side] = {
            "along_current": [
                follow(z, lo) for z, (lo, _) in zip(zones, rows, strict=True)
            ],
            "beside_bars": power(adjacent),
            "open_gap": power(a[:, 116:166]),
            "lower_gap": power(a[:, 244:292]),
            "kerb": power(a[:, 349:392]),
        }
    signal = np.mean(exposure, axis=0)
    result["brightness"] = {
        "mean": float(signal.mean()),
        "largest_step": float(abs(np.diff(signal)).max()),
        "median_step": float(np.median(abs(np.diff(signal)))),
    }
    Path(trial, "glimmer.json").write_text(json.dumps(result, indent=2))
    print(trial, result, flush=True)


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        if arg in ("grid", "ripple"):
            candidate = "D4" if arg == "ripple" else "D3"
            grid(
                "danube-glimmer" if arg == "grid" else "danube-ripples",
                [
                    (
                        version,
                        "Budapest",
                        f"crop=704:396:{x}:566,",
                        f"V6{version}   /   {side} rail",
                    )
                    for x, side in ((0, "Left"), (1216, "Right"))
                    for version in ("D2", candidate)
                ],
            )
        else:
            evaluate(arg)
