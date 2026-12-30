"""Lounge G. Reuse E's unshaded right-hand wood to measure both F and G."""

import json
import math
from contextlib import ExitStack
from pathlib import Path

import cv2 as cv
import numpy as np
from deliver_lounge import header, lum, packet, publish, reader
from integration import G_KERNEL, G_OFFSET, G_OPACITY
from review_c import align
from review_d import comparison
from review_f import check_source, close_up, measure

NAMES = ["LoungeF-English.mp4", "LoungeG-English.mp4"]
LABELS = ("F   /   Previous shadow", "G   /   Lower, softer shadow")


def review():
    check_source()
    a, b = [json.loads(Path(f"Lounge{k}.scene.json").read_text()) for k in "FG"]
    assert b.pop("integration") == dict(
        a.pop("integration"),
        offset=list(G_OFFSET),
        shadow_kernel=list(G_KERNEL),
        shadow_opacity=G_OPACITY,
        shadow_ev=math.log2(1 - G_OPACITY),
        shadow_curve="linear key removal",
    )
    for field in (
        "analysis",
        "profile",
        "windows",
        "detail",
        "start",
        "scene",
        "plate_source",
        "restoration",
        "motion",
        "aligned_sha256",
        "badge_sha256",
    ):
        assert a[field] == b[field], field
    publish("LoungeG")
    assert packet(NAMES[0], "a") == packet(NAMES[1], "a")
    tracks = []
    with ExitStack() as stack:
        reference = reader(stack, "LoungeE-English.mp4")

        def observe(i, frames):
            if i == 101:
                cv.imwrite(
                    "FG-shadow.png",
                    np.hstack(
                        [
                            np.vstack([header(790, label), f[165:800, 1000:1790]])
                            for f, label in zip(frames, LABELS)
                        ]
                    ),
                )
            source = np.frombuffer(
                reference.stdout.read(1920 * 1080 * 3), np.uint8
            ).reshape(1080, 1920, 3)
            e = align(source, round(i * 25 / 24) / 25)
            hair, ef, *_ = measure(e, frames[0])
            _, eg, *_ = measure(e, frames[1], np.s_[455:499, 1450:1595])
            patches = [
                np.s_[332:374, 1454:1478],
                np.s_[450:492, 1454:1478],
                np.s_[802:855, 1732:1760],
                np.s_[168:230, 935:1065],
            ]
            tracks.append(
                [hair, ef, eg]
                + [lum(f[p]).mean() for p in patches for f in (e, *frames)]
            )

        comparison(NAMES, "FG", LABELS, observe)
        assert reference.wait() == 0
    vals = np.array(tracks)
    result = {
        "median_luma_temple_jaw_arm_control_E_F_G": np.median(vals[:, 3:], axis=0)
        .reshape(4, 3)
        .tolist(),
        "correlation_hair_with_F_G": np.corrcoef(vals[:, :3].T)[0, 1:].tolist(),
        "hair_F_G_motion_255_to_300_px": (vals[300, :3] - vals[255, :3]).tolist(),
        "max_step_F_G_px": abs(np.diff(vals[:, 1:3], axis=0)).max(axis=0).tolist(),
    }
    print(result)
    Path("lounge-g.json").write_text(json.dumps(result, indent=2))
    close_up("FG", NAMES)


if __name__ == "__main__":
    cv.setNumThreads(1)
    review()
