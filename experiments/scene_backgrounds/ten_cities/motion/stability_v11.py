"""Measure decoded motion after compensating the shared camera transform."""

import json
from pathlib import Path

import cv2 as cv
import numpy as np

from review import camera
from review_motion_v11 import CLIPS, TRIALS

# Regions stay clear of moving traffic and water. Use each clip's own landmarks.
POSTS = {
    "V11B": [(4, 617, 160, 351), (1740, 595, 176, 346), (1390, 703, 76, 170)],
    "V11C": [(4, 617, 160, 351), (1740, 581, 176, 346), (1412, 700, 76, 165)],
    "V10Light": [(18, 643, 202, 353), (1705, 586, 195, 295), (1460, 685, 82, 151)],
    "SeineF": [(24, 591, 205, 325), (1630, 596, 206, 320)],
}


def measure(key, path):
    cap = cv.VideoCapture(str(path))
    samples = {}
    reference = {}
    last = {}

    def record(label, x):
        samples.setdefault(label, []).append(float(x))

    match = {}
    for n in range(360):
        ok, frame = cap.read()
        assert ok, (key, n)
        if n in (0, 138, 300):
            still = cv.imread(f"../v11/stills/{key}-{n}.png")
            match[n] = round(float(cv.absdiff(frame, still).mean()), 3)
        lum = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        z, dx, dy = camera(((2 * n + 1) * 25 // 48) / 25)
        m = cv.getRotationMatrix2D((959.5, 539.5), 0, z)
        m[:, 2] += [dx, dy]
        for zone, (x, y, w, h) in zip(("left", "right", "ornament"), POSTS[key]):
            t = m.copy()
            t[:, 2] += m[:, :2] @ [x, y]
            view = cv.warpAffine(
                lum,
                t,
                (w, h),
                flags=cv.INTER_CUBIC | cv.WARP_INVERSE_MAP,
                borderMode=cv.BORDER_REPLICATE,
            )
            view = cv.GaussianBlur(view, (5, 5), 1.2)
            if n == 0:
                pts = cv.goodFeaturesToTrack(view, 36, 0.06, 8)
                assert len(pts) >= 3
                reference[zone] = (view, pts)
            ref, pts = reference[zone]
            cur, good, _ = cv.calcOpticalFlowPyrLK(
                ref, view, pts, None, winSize=(25, 25), maxLevel=1
            )
            delta = (cur - pts)[good[:, 0] > 0, 0]
            record(zone + "_px", np.linalg.norm(np.median(delta, axis=0)))
            if n:
                record(zone + "_delta", cv.absdiff(view, last[zone]).mean())
            last[zone] = view
        offset = 10 if key == "SeineF" else 0
        for name, patch in (
            ("hands", lum[690:1060, 600 + offset : 1270 + offset]),
            ("face", lum[165:382, 832 + offset : 1010 + offset]),
        ):
            if n:
                record(name, cv.absdiff(last[name], patch).mean())
            last[name] = patch.copy()
        if key in TRIALS:
            # Estimate clearance from rightmost dark sleeve near the lower bar
            # to the ornamental collar's left edge (approximately 30 px off axis).
            strip = cv.GaussianBlur(lum[810:825, 1200:1395], (5, 5), 1)
            xs = np.where(np.median(strip, axis=0) < 55)[0]
            assert len(xs)
            x0 = (1424 if key == "V11B" else 1446) - 30
            record("gap_estimate", z * (x0 - 959.5) + 959.5 + dx - (1200 + xs[-1]))
    assert not cap.read()[0]
    cap.release()
    fields = {
        label: np.percentile(arr, [50, 95, 100]).round(3).tolist()
        for label, arr in samples.items()
        if label.endswith(("_px", "_delta"))
    }
    fields["still_mae"] = match
    fields["peak_hand_frame"] = int(np.argmax(samples["hands"])) + 1
    if key in TRIALS:
        fields["min_gap_estimate"] = round(min(samples["gap_estimate"]), 1)
        fields["closest_frame"] = int(np.argmin(samples["gap_estimate"]))
    return fields, samples


if __name__ == "__main__":
    cv.setNumThreads(2)
    results = {}
    for key, path in CLIPS.items():
        result, signals = measure(key, path)
        if key == "V10Light":
            baseline = signals
        for patch in ("hands", "face"):
            result[patch + "_corr"] = round(
                float(np.corrcoef(signals[patch], baseline[patch])[0, 1]), 6
            )
        results[key] = result
        print(key, result, flush=True)
    Path("stability.json").write_text(
        json.dumps(
            {
                "frames_per_clip": 360,
                "summary": "median, p95, max. Pixel displacements relative to first frame, delta is mean luma change between adjacent stabilized crops.",
                "clips": results,
            },
            indent=2,
        )
    )
