"""Matched Budapest test and six-second, ferry-registered reflection check."""

import json
from pathlib import Path

import cv2 as cv
import numpy as np

from review_motion_v15 import OUTPUT, deliver, frame, label, match, review


def inspect(path):
    cap = cv.VideoCapture(str(path))
    crops = []
    for n in range(360):
        ok, full = cap.read()
        assert ok
        crops.append(frame(full, n))
    cap.release()
    gray = [cv.cvtColor(f, cv.COLOR_BGR2GRAY) for f in crops]
    aligned = []
    for n in range(72, 216):
        dx, dy, score = match(
            gray[96], gray[n], 265, 111, 119, 30, (n - 96) * 29.51 / 24
        )
        assert score > 0.96
        # Retain the stern half of the ferry that stays outside the presenter.
        aligned.append(cv.getRectSubPix(crops[n], (230, 82), (303.5 + dx, 123.5 + dy)))
    stack = np.float32(aligned)
    # Water 6 to 14 pixels below the nominal line. Measure horizontally
    # varying red minus blue detail to avoid the long horizontal hull edge.
    water = stack[:, 68:77, :, 2] - stack[:, 68:77, :, 0]

    def detail(a):
        return a - cv.GaussianBlur(a, (0, 1), 10)

    residual = np.stack([detail(row)[:, 15:-15] for row in water])
    gray_stack = stack @ np.float32([0.114, 0.587, 0.299])
    stripe = gray_stack[:, :, 20:210].mean(2)
    # A fixed unoccluded river patch aft of the ferry. Compare with the same
    # patch after the trail dissipates. Its own background varies with time.
    patches = {}
    for x in (183, 210, 233):
        passed = (x - 43) / 29.55
        samples = np.array([f[143:154, x - 4 : x + 5].mean() for f in gray])
        t = np.arange(360) / 24 - passed
        floor = samples[(t > 5.5) & (t < 8)].mean()
        patches[x] = [
            round(float(samples[(t >= i) & (t < i + 1)].mean() - floor), 2)
            for i in range(5)
        ]
    stats = {
        "averaged_chroma_detail_rms": float(np.sqrt((residual.mean(0) ** 2).mean())),
        "instant_chroma_detail_rms": float(np.sqrt((residual**2).mean())),
        "darkest_mean_waterline_row": float(stripe[:, 57:67].min(axis=1).mean()),
        "fixed_patch_luma_above_later_water_by_second": patches,
    }
    return stats, cv.resize(
        stack.mean(0).round().astype("uint8"), (920, 328), interpolation=cv.INTER_CUBIC
    )


if __name__ == "__main__":
    old = Path("../v15-motion")
    deliver(old, "V16")
    review(old / OUTPUT, ("V15", "V16"))
    data = {}
    views = []
    for name, path in (("V15", old / OUTPUT), ("V16", OUTPUT)):
        data[name], pic = inspect(path)
        views.extend(
            [label(name + "    /    Cabin aligned, 3 to 9 seconds averaged", 920), pic]
        )
    cv.imwrite("aligned.png", np.vstack(views))
    Path("waterline.json").write_text(json.dumps(data, indent=2))
    print(data)
