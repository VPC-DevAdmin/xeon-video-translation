"""Compare the two finished 1080p Wan videos and the model grid before occlusion."""

import json
from pathlib import Path

import cv2 as cv
import numpy as np

from review_line2 import audit


def colour(a, b):
    # Fixed selection from the reference only. Stay clear of the presenter's
    # hand area, the hot marker lights and the ironwork.
    s, t = [
        np.hstack((frame[660:754, 165:452], frame[660:754, 1420:1740]))
        for frame in (a, b)
    ]
    ref = cv.cvtColor(s, cv.COLOR_BGR2HSV)
    h, v, l = cv.split(ref)
    m = (
        cv.erode(
            np.uint8((h > 10) & (h < 28) & (v > 115) & (l > 60) & (l < 190)),
            np.ones((11, 11), "uint8"),
        )
        > 0
    )
    if m.sum() < 500:
        return None
    return [
        float(np.median(channel[m]))
        for f in [s, t]
        for channel in [
            cv.cvtColor(f, cv.COLOR_BGR2HSV)[:, :, 1],
            cv.cvtColor(f, cv.COLOR_BGR2YCrCb)[:, :, 0],
        ]
    ]


def audit_pair():
    prev = Path("../wan-b-02")
    clips = [prev / "Wan-English.mp4", Path("Wan-English.mp4")]
    assert audit(clips[0]) == audit(clips[1])
    for name in ["window.csv", "interaction.csv"]:
        assert np.allclose(
            *[np.loadtxt(p, delimiter=",") for p in [prev / name, Path(name)]],
            atol=1e-5,
        )
    pair = [cv.VideoCapture(str(p)) for p in clips]
    rgb = []
    regions = []
    for n in range(120):
        (ok_a, a), (ok_b, b) = [c.read() for c in pair]
        assert ok_a and ok_b
        measure = colour(a, b)
        if measure and n <= 62:
            rgb.append(measure)
        d = cv.absdiff(a, b)
        regions.append([d.mean(), d[152:302, 832:976].mean(), d[610:1020, :143].mean()])
    for c in pair:
        c.release()
    m = np.array(rgb)
    r = np.array(regions)
    assert len(rgb) > 38
    return {
        "panel_samples_frames": len(rgb),
        "median_panel_saturation_change_percent": float(
            np.median(100 * (m[:, 2] / m[:, 0] - 1))
        ),
        "median_panel_luma_change": float(np.median(m[:, 3] - m[:, 1])),
        "mean_face_patch_abs_difference_0_255": float(r[:, 1].mean()),
        "mean_frame_abs_difference_after_3.6s": float(r[87:, 0].mean()),
        "matching_audio": True,
        "matching_light_traces": True,
    }


if __name__ == "__main__":
    report = audit_pair()
    Path("quality.json").write_text(json.dumps(report, indent=2))
    print(report)
