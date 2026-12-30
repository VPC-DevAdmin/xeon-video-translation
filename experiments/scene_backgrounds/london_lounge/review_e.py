"""Compare the two lounge renders after removing their common camera move."""

import json
from pathlib import Path

import cv2 as cv
import numpy as np
from deliver_lounge import header, lum, packet, publish
from review_d import comparison

NAMES = ["LoungeD-English.mp4", "LoungeE-English.mp4"]
LABELS = ("D   /   Control", "E   /   Glass, shadow and practical lights")


def review():
    a, b = [json.loads(Path(f"Lounge{k}.scene.json").read_text()) for k in "DE"]
    for key in (
        "analysis",
        "profile",
        "detail",
        "windows",
        "start",
        "restoration",
        "plate_source",
        "aligned_sha256",
        "badge_sha256",
    ):
        assert a[key] == b[key], key
    assert b["profile"]["scale"] == 0.85
    publish("LoungeE")
    assert packet(NAMES[0], "a") == packet(NAMES[1], "a")
    tracks = []
    template = []

    def observe(i, frames):
        if i == 101:

            def panel(f, label):
                return np.vstack(
                    [header(760, label), f[198:594, 1020:1780], f[583:979, 40:800]]
                )

            cv.imwrite(
                "DE-details.png",
                np.hstack([panel(f, label) for f, label in zip(frames, LABELS)]),
            )
        vals = []
        for j, f in enumerate(frames):
            tower = lum(f[400:590, 255:430])
            if i == 0:
                template.append(tower)
            _, m = cv.findTransformECC(
                template[j],
                tower,
                np.eye(2, 3, dtype="f"),
                cv.MOTION_TRANSLATION,
                (cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 15, 0.0001),
            )
            vals.append(
                [
                    *m[:, 2],
                    lum(f[752:814, 132:220]).mean(),
                    lum(f[253:320, 1789:1841]).mean(),
                    lum(f[366:442, 1156:1199]).mean(),
                    lum(f[365:428, 1033:1088]).mean(),
                    lum(f[172:220, 940:1100]).mean(),
                ]
            )
        tracks.append(vals)

    comparison(NAMES, "DE", LABELS, observe)
    tracks = np.array(tracks)
    result = {
        "tower_travel_px_xy": np.ptp(tracks[:, :, :2], axis=0).tolist(),
        "shade_sconce_peak_to_peak_luma": np.ptp(tracks[:, :, 2:4], axis=0).tolist(),
        "shade_sconce_max_frame_step": np.abs(np.diff(tracks[:, :, 2:4], axis=0))
        .max(0)
        .tolist(),
        "shadow_adjacent_high_wall_median_luma": np.median(
            tracks[:, :, 4:], axis=0
        ).tolist(),
    }
    print(result)
    Path("lounge-e.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    cv.setNumThreads(1)
    review()
