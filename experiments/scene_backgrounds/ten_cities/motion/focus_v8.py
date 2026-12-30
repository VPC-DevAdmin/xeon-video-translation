"""Measure focus and temporal behavior on the matched 24 Hz deliveries.

Detail = RMS luma residual after Gaussian low-pass at sigma 1.35 pixels.
Use the same projected source-skin mask on all three clips. Its inner
region avoids sleeve or background pixels contributing to skin detail.
"""

import json
from pathlib import Path

import cv2 as cv
import numpy as np

from review import camera
from review_motion_v8 import CLIPS


def inspect():
    cv.setNumThreads(2)
    log = np.load("focus.npz")
    traces = log["traces"]
    maps = log["maps"].astype("f")
    assert traces.shape == (375, 10) and np.isfinite(traces).all()
    offset = ((2 * np.arange(360) + 1) * 25) // 48
    samples = traces[offset]
    stats = {}
    captures = [cv.VideoCapture(str(v)) for v in CLIPS.values()]
    prev = [None] * 3
    diff = [[] for _ in captures]
    sharp = [[] for _ in captures]
    stills = {}
    for n, j in enumerate(offset):
        z, dx, dy = camera(j / 25)
        transform = cv.getRotationMatrix2D((959.5, 539.5), 0, z)
        transform[:, 2] += [dx, dy]
        # V8's hand masks are pooled in source coordinates before x=-10.
        skin = cv.resize(maps[j, 0], (1040, 520))[32:, 150:934]
        mask = skin > 0.73
        for k, cap in enumerate(captures):
            ok, frame = cap.read()
            assert ok
            y = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)

            def region(x, y0, w, h, transform=transform, k=k, y=y):
                m = transform.copy()
                m[:, 2] += m[:, :2] @ np.array([x + 10 * (k == 2), y0])
                return cv.warpAffine(
                    y, m, (w, h), flags=cv.INTER_CUBIC | cv.WARP_INVERSE_MAP
                ).astype("f")

            gesture = region(540, 592, 784, 488)
            face = region(834, 185, 144, 195)
            crown = region(774, 61, 259, 118)
            sleeve = region(457, 614, 153, 233)
            rail = region(114, 592, 126, 265) if k < 2 else region(280, 595, 85, 245)
            rois = [gesture, face, crown, sleeve, rail]
            if prev[k] is not None:
                diff[k].append(
                    [np.abs(a - b).mean() for a, b in zip(rois, prev[k], strict=True)]
                )
            prev[k] = rois
            high = gesture - cv.GaussianBlur(gesture, (0, 0), 1.35)
            sharp[k].append(
                [
                    np.sqrt(np.mean(high[mask] ** 2)),
                    np.sqrt(np.mean(high[230:300, 365:435] ** 2)),
                ]
            )
            if k == 1 and n in (0, 138, 300):
                still = cv.imread(f"../stills/V8Mix-{n}.png", 0)
                stills[int(n)] = float(cv.absdiff(still, y).mean())
    for c in captures:
        c.release()
    sharp = np.array(sharp, dtype=float)
    diff = np.array(diff, dtype=float)
    assert np.isfinite(sharp).all()
    stats["stills_mean_absolute_error"] = stills
    stats["frame_change"] = {}
    for i, zone in enumerate(["gesture", "face", "hair", "left_sleeve", "barrier"]):
        vals = diff[:, :, i]
        stats["frame_change"][zone] = {
            "median": np.median(vals, axis=1).round(3).tolist(),
            "peak_frame": (1 + vals.argmax(axis=1)).tolist(),
            "peak": vals.max(axis=1).round(3).tolist(),
            "correlation_with_V8": np.corrcoef(vals)[1].round(5).tolist(),
        }
    stats["clips"] = list(CLIPS)
    stats["detail_rms"] = {}
    for name, start, end in [
        ("rest", 0, 24),
        ("small gesture", 132, 149),
        ("open palms", 296, 306),
        ("return", 314, 333),
    ]:
        stats["detail_rms"][name] = {
            "frames": [start, end - 1],
            "hand": np.median(sharp[:, start:end, 0], axis=1).round(3).tolist(),
        }
        if name == "open palms":
            stats["detail_rms"][name]["exposed badge"] = (
                np.median(sharp[:, start:end, 1], axis=1).round(3).tolist()
            )
    stats["sigma_px"] = {
        "min": samples[:, 4:6].min(axis=0).round(4).tolist(),
        "max": samples[:, 4:6].max(axis=0).round(4).tolist(),
        "max_step": abs(np.diff(samples[:, 4:6], axis=0)).max(axis=0).round(4).tolist(),
    }
    stats["source_hand_focus_mean_weight_on_badge_center_296_305"] = float(
        maps[offset[296:306], 1, 34:45, 64:73].mean()
    )
    high = samples[:, 4:6].max(axis=1) > 1.0
    stats["above_one_pixel"] = np.flatnonzero(high).tolist()
    np.savetxt(
        "hand-focus.csv",
        np.column_stack(
            [np.arange(360), offset + 437, samples[:, 4:8], sharp[:, :, 0].T]
        ),
        fmt="%.5f",
        delimiter=",",
        header="frame,source,sigma_l,sigma_r,coverage_l,coverage_r,hand_v7,hand_v8,hand_seine",
        comments="",
    )
    Path("stability.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    inspect()
