"""Compare identical English frames, following the source face track through camera motion."""

import hashlib
import json
from contextlib import ExitStack
from pathlib import Path

import cv2 as cv
import numpy as np
from review_rail import LABELS, publish, side_by_side
from review_seine import header, lum, packet

KEYS = ("EFlare", "F")
BOXES = {
    "forehead": (191, 141),
    "left_cheek": (139, 256),
    "right_cheek": (269, 254),
    "eyes": (155, 213),
    "mouth": (206, 311),
    "hair": (199, 80),
}


def measure(stack):
    from inspect_clips import reader
    from integration import camera

    track = json.loads(Path("track.json").read_text())
    meta, trial = [json.loads(Path(f"Seine{k}.scene.json").read_text()) for k in KEYS]
    source = Path(__file__).with_name("seine_skin.py")
    assert (
        hashlib.sha256(source.read_bytes()).hexdigest()
        == trial["source_assets"][source.name]
    )
    assert trial["baseline"] == "SeineEFlare"
    assert meta["restoration"]["track"] == track["sha256"]
    for name in (
        "plate_sha256",
        "depth_sha256",
        "start",
        "profile",
        "analysis",
        "windows",
        "restoration",
    ):
        assert trial[name] == meta[name], name
    publish("F")
    movies = [f"Seine{k}-English.mp4" for k in KEYS]
    assert packet(movies[0], "a") == packet(movies[1], "a")
    caps = [reader(stack, name) for name in movies]
    frames = []
    power = []
    changes = []
    prior = None
    for i in range(360):
        tick = int((i + 0.5) * 25 / 24)
        n = ((2 * (tick + trial["start"]) + 1) * 60 - 1) // 50 - track["first"]
        u, v, _ = track["track"][n]
        zoom, dx, dy = camera(tick / 25)
        x = round(959.5 + zoom * (u + 208 - 959.5) + dx) - 208
        y = round(539.5 + zoom * (v + 208 - 539.5) + dy) - 208
        images = []
        for cap in caps:
            f = np.frombuffer(cap.stdout.read(1920 * 1080 * 3), np.uint8).reshape(
                1080, 1920, 3
            )
            images.append(f[y : y + 416, x : x + 416].copy())
        if i in (0, 116, 300):
            frames.append(
                np.hstack(
                    [
                        cv.resize(
                            f[64:384, 70:350], (560, 640), interpolation=cv.INTER_CUBIC
                        )
                        for f in images
                    ]
                )
            )
        pair = [lum(f) for f in images]
        bands = [g - cv.GaussianBlur(g, (0, 0), 1) for g in pair]

        def crops(a):
            return np.stack(
                [a[cy - 10 : cy + 10, cx - 13 : cx + 13] for cx, cy in BOXES.values()]
            )

        power.append([crops(b).std(axis=(1, 2)) for b in bands])
        if prior is not None:
            prev, old = prior
            # One common E Flare flow. Measure change of the same fine
            # band after compensating for residual motion in each crop.
            flow = cv.calcOpticalFlowFarneback(
                pair[0], prev, None, 0.5, 3, 19, 3, 5, 1.1, 0
            )
            yy, xx = np.indices(prev.shape, dtype="f")
            residual = []
            for new, ref in zip(bands, old):
                aligned = cv.remap(
                    ref, xx + flow[:, :, 0], yy + flow[:, :, 1], cv.INTER_CUBIC
                )
                residual.append(np.mean(abs(crops(new - aligned)), axis=(1, 2)))
            changes.append(residual)
        prior = pair[0], bands
    for cap in caps:
        assert cap.wait() == 0
    names = ["E Flare   /   Control", "F   /   Source texture"]
    top = np.hstack([header(560, label) for label in names])
    cv.imwrite("Skin.png", np.vstack([top, frames[0]]))
    cv.imwrite("Skin-sequence.png", np.vstack([top, *frames]))
    report = {}
    for key, series in [("detail", power), ("motion_compensated_change", changes)]:
        values = np.median(series, axis=0)
        report[key] = {
            k: dict(zip(BOXES, row.tolist())) for k, row in zip(KEYS, values)
        }
    print(report, flush=True)
    Path("Skin.json").write_text(json.dumps(report, indent=2))
    LABELS.update(dict(zip(KEYS, names)))
    side_by_side(
        KEYS,
        "Skin-motion",
        "crop=444:450:696:50,scale=888:900:flags=bicubic",
        (1776, 900),
    )


if __name__ == "__main__":
    cv.setNumThreads(2)
    with ExitStack() as stack:
        measure(stack)
