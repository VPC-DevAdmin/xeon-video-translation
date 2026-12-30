"""Isolate shadow height, reusing F's position and G's light loss and softness."""

import json
import subprocess as sp
from contextlib import ExitStack
from pathlib import Path

import cv2 as cv
import numpy as np
from deliver_lounge import FF, header, lum, packet, publish, reader, verify
from integration import F_OFFSET
from review_c import align
from review_d import comparison
from review_f import measure

NAMES = ["LoungeG-English.mp4", "LoungeH-English.mp4"]
LABELS = ("G   /   Lower shadow", "H   /   Original height, softer shadow")


def review():
    g, h = [json.loads(Path(f"Lounge{k}.scene.json").read_text()) for k in "GH"]
    assert h["integration"] == dict(g["integration"], offset=list(F_OFFSET))
    for key in (
        "analysis",
        "profile",
        "detail",
        "windows",
        "start",
        "restoration",
        "scene",
        "plate_source",
        "motion",
        "aligned_sha256",
        "badge_sha256",
    ):
        assert h[key] == g[key], key
    publish("LoungeH")
    assert packet(NAMES[0], "a") == packet(NAMES[1], "a")
    tracks = []
    with ExitStack() as stack:
        ref = reader(stack, "LoungeE-English.mp4")

        def observe(i, frames):
            raw = np.frombuffer(ref.stdout.read(1920 * 1080 * 3), np.uint8).reshape(
                1080, 1920, 3
            )
            e = align(raw, round(i * 25 / 24) / 25)
            h = frames[1]
            hair, edge, *_ = measure(e, h, np.s_[388:435, 1450:1595])
            patches = [
                np.s_[332:374, 1454:1478],
                np.s_[450:492, 1454:1478],
                np.s_[802:855, 1732:1760],
                np.s_[168:230, 935:1065],
            ]
            tracks.append([hair, edge] + [lum(h[p]).mean() for p in patches])

        comparison(NAMES, "GH", LABELS, observe)
        assert ref.wait() == 0
    tracks = np.array(tracks)
    result = {
        "median_luma_temple_jaw_arm_control_H": np.median(
            tracks[:, 2:], axis=0
        ).tolist(),
        "hair_shadow_correlation": float(np.corrcoef(tracks[:, :2].T)[0, 1]),
        "hair_shadow_motion_255_to_300_px": (
            tracks[300, :2] - tracks[255, :2]
        ).tolist(),
    }
    print(result)
    Path("lounge-h.json").write_text(json.dumps(result, indent=2))
    # Unstabilized, pixel-for-pixel crops of the actual deliveries.
    titles = [
        "F   /   Original",
        "G   /   Softer, 70 px lower",
        "H   /   Softer, original height",
    ]
    cv.imwrite("FGH-header.png", np.hstack([header(640, k) for k in titles]))
    sources = []
    for k in "FGH":
        sources += ["-i", f"Lounge{k}-English.mp4"]
    graph = "".join(f"[{i}:v]crop=640:872:1150:176[p{i}];" for i in range(3))
    graph += "[p0][p1][p2]hstack=3[p];[3:v]format=yuv420p[header];[header][p]vstack=2:shortest=1[out]"
    sp.run(
        FF
        + sources
        + [
            "-loop",
            "1",
            "-framerate",
            "24",
            "-i",
            "FGH-header.png",
            "-filter_complex",
            graph,
            "-map",
            "[out]",
            "-map",
            "1:a",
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
            "FGH-shadow.mp4",
        ],
        check=True,
    )
    verify("FGH-shadow.mp4", (1920, 914))
    sp.run(
        FF
        + ["-ss", "4.208", "-i", "FGH-shadow.mp4", "-frames:v", "1", "FGH-shadow.png"],
        check=True,
    )


if __name__ == "__main__":
    cv.setNumThreads(1)
    review()
