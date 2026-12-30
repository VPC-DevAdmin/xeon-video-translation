"""Measure F and I on the same moving strip of wall beside the ear."""

import json
from contextlib import ExitStack
from pathlib import Path

import cv2 as cv
import numpy as np
from deliver_lounge import header, lum, packet, publish, reader
from integration import I_OFFSET, I_SCALE, I_SHADOW_EV
from review_c import align
from review_d import comparison
from review_f import check_source, close_up, measure

NAMES = ["LoungeF-English.mp4", "LoungeI-English.mp4"]
LABELS = ("F   /   Original shadow", "I   /   Half the offset and stops")


def review():
    check_source()
    f, i = [json.loads(Path(f"Lounge{k}.scene.json").read_text()) for k in "FI"]
    assert i["integration"] == dict(
        f["integration"],
        offset=list(I_OFFSET),
        projection_scale=I_SCALE,
        shadow_ev=I_SHADOW_EV,
    )
    for key in (
        "analysis",
        "profile",
        "detail",
        "start",
        "windows",
        "restoration",
        "scene",
        "plate_source",
        "motion",
        "aligned_sha256",
        "badge_sha256",
    ):
        assert f[key] == i[key], key
    publish("LoungeI")
    assert packet(NAMES[0], "a") == packet(NAMES[1], "a")
    tracks = []
    with ExitStack() as stack:
        ref = reader(stack, "LoungeE-English.mp4")

        def observe(n, frames):
            if n == 101:
                cv.imwrite(
                    "FI-shadow.png",
                    np.hstack(
                        [
                            np.vstack([header(680, label), im[172:878, 1110:1790]])
                            for im, label in zip(frames, LABELS)
                        ]
                    ),
                )
            e = align(
                np.frombuffer(ref.stdout.read(1920 * 1080 * 3), np.uint8).reshape(
                    1080, 1920, 3
                ),
                round(n * 25 / 24) / 25,
            )
            # The ear is brighter in red than the adjacent walnut. Use E to
            # register this boundary independently of either cast shadow.
            y = slice(396, 419)
            red = e[y, 1400:1480, 2].mean(0)
            ear = 1400 + int(np.flatnonzero(red > 125)[-1])
            sample = np.s_[y, ear + 7 : ear + 17]
            region = np.s_[y, ear + 5 : ear + 140]
            hair, ef, *_ = measure(e, frames[0], region)
            _, ei, *_ = measure(e, frames[1], region)
            tracks.append(
                [hair, ear, ef, ei] + [lum(im[sample]).mean() for im in (e, *frames)]
            )

        comparison(NAMES, "FI", LABELS, observe)
        assert ref.wait() == 0
    a = np.array(tracks)
    loss = a[:, 4:5] - a[:, 5:]
    result = {
        "median_shadow_reach_from_ear_px_F_I": np.median(
            a[:, 2:4] - a[:, 1:2], axis=0
        ).tolist(),
        "median_luma_E_F_I": np.median(a[:, 4:], axis=0).tolist(),
        "median_shadow_drop_ratio_I_F": float(np.median(loss[:, 1] / loss[:, 0])),
        "hair_F_I_motion_frames_255_to_300_px": (
            a[300, [0, 2, 3]] - a[255, [0, 2, 3]]
        ).tolist(),
        "hair_shadow_correlation_F_I": np.corrcoef(a[:, [0, 2, 3]].T)[0, 1:].tolist(),
    }
    print(result)
    Path("lounge-i.json").write_text(json.dumps(result, indent=2))
    close_up("FI", NAMES)


if __name__ == "__main__":
    cv.setNumThreads(1)
    review()
