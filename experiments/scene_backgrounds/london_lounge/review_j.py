"""Compare Lounge J to I with frame-registered window measurements."""

import hashlib
import json
import subprocess as sp
from pathlib import Path

import cv2 as cv
import numpy as np
from deliver_lounge import FF, lum, packet, publish, verify
from jamb import LAMP_SCALE, PANE_BOTTOM, PANE_RIGHT, RETURN, SECONDARY
from review_d import comparison

NAMES = ["LoungeI-English.mp4", "LoungeJ-English.mp4"]
LABELS = ("I   /   Original window", "J   /   Recessed window and reflections")


def review():
    a, b = [json.loads(Path(f"Lounge{k}.scene.json").read_text()) for k in "IJ"]
    for field in (
        "analysis",
        "profile",
        "detail",
        "windows",
        "start",
        "restoration",
        "motion",
        "plate_source",
        "aligned_sha256",
        "badge_sha256",
    ):
        assert a[field] == b[field], field
    assert b["profile"]["scale"] == 0.85 and b["scene"] == "LoungeJ"
    assert (
        b["joinery_source"]
        == hashlib.sha256(
            Path(__file__).with_name("joinery_j.png").read_bytes()
        ).hexdigest()
    )
    assert b["integration"] == dict(
        a["integration"],
        shade_scale=LAMP_SCALE,
        shade_return=RETURN,
        secondary_fraction=SECONDARY,
        glass_corner=[PANE_RIGHT, PANE_BOTTOM],
    )
    publish("LoungeJ")
    assert packet(NAMES[0], "a") == packet(NAMES[1], "a")
    samples = []
    towers = []

    def observe(i, frames):
        pair = []
        for k, frame in enumerate(frames):
            tower = lum(frame[401:588, 258:428])
            if i == 0:
                towers.append(tower)
            _, mat = cv.findTransformECC(
                towers[k],
                tower,
                np.eye(2, 3, dtype="f"),
                cv.MOTION_TRANSLATION,
                (cv.TERM_CRITERIA_COUNT | cv.TERM_CRITERIA_EPS, 15, 0.0001),
            )
            # Measure first dark vertical glazing edge after removing camera drift.
            sky = lum(frame[152:383, 795:890]).mean(0)
            edge = np.argmax(sky < sky[:15].mean() * 0.67)
            assert 0 < edge < 94
            patches = [
                np.s_[916:944, 589:749],
                np.s_[532:772, 853:868],
                np.s_[358:419, 1450:1475],
                np.s_[722:775, 280:318],
            ]
            pair.append([*mat[:, 2], edge, *[lum(frame[p]).mean() for p in patches]])
        samples.append(pair)

    comparison(NAMES, "IJ", LABELS, observe)
    a = np.array(samples)
    metrics = {
        "tower_travel_xy_px_I_J": np.ptp(a[:, :, :2], axis=0).tolist(),
        "jamb_travel_px_I_J": np.ptp(a[:, :, 2], axis=0).tolist(),
        "max_step_sill_jamb_shadow_reflection_I_J": np.abs(np.diff(a[:, :, 3:], axis=0))
        .max(0)
        .tolist(),
        "median_sill_jamb_shadow_reflection_I_J": np.median(
            a[:, :, 3:], axis=0
        ).tolist(),
    }
    print(metrics)
    Path("lounge-j.json").write_text(json.dumps(metrics, indent=2))
    graph = (
        "[0:v]crop=1920:42:0:0[title];"
        "[1:v]crop=960:846:0:234[left];[2:v]crop=960:846:0:234[right];"
        "[left][right]hstack=2[p];[title][p]vstack=2[out]"
    )
    sp.run(
        FF
        + [
            "-i",
            "IJ.mp4",
            "-i",
            NAMES[0],
            "-i",
            NAMES[1],
            "-filter_complex",
            graph,
            "-map",
            "[out]",
            "-map",
            "2:a",
            "-c:a",
            "copy",
            "-colorspace",
            "bt709",
            "-pix_fmt",
            "yuv420p",
            "-c:v",
            "libx264",
            "-crf",
            "14",
            "-preset",
            "veryfast",
            "-movflags",
            "+faststart",
            "IJ-detail.mp4",
        ],
        check=True,
    )
    verify("IJ-detail.mp4", (1920, 888))
    sp.run(
        FF + ["-ss", "4.208", "-i", "IJ-detail.mp4", "-frames:v", "1", "IJ-detail.png"],
        check=True,
    )


if __name__ == "__main__":
    cv.setNumThreads(1)
    review()
