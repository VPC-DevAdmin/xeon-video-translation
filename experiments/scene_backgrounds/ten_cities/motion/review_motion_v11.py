"""Run from v11-motion after copying the two per-angle worker outputs."""

import json
import subprocess as sp
from pathlib import Path

import cv2 as cv
import numpy as np

from review import BASE, FF, REF, packet, same_clock

CONTROL = Path("../v10mix-e2-light")
TRIALS = ("V11B", "V11C")
CLIPS = {
    "V10Light": CONTROL / "Budapest-English.mp4",
    "SeineF": BASE,
    **{k: Path(k) / "Budapest-English.mp4" for k in TRIALS},
}
LABELS = {
    "V10Light": "V10Mix-E2   /   Revised lighting",
    "SeineF": "Seine F   /   Benchmark",
    "V11B": "V11B   /   3 degrees",
    "V11C": "V11C   /   7 degrees",
}


def prepare():
    control = json.loads((CONTROL / "Budapest.scene.json").read_text())
    assert control["treatment"]["name"] == "V10Mix-E2-Light"
    still = json.loads(Path("../v11/stills/manifest.json").read_text())
    for key in TRIALS:
        root = Path(key)
        audit = json.loads((root / "Budapest.scene.json").read_text())
        for name in ("analysis", "detail", "start", "windows", "restoration"):
            assert audit[name] == control[name] == REF[name], name
        assert audit["profile"] == control["profile"] == still["profile"]
        assert audit["profile"]["scale"] == 1
        treatment = audit["treatment"]
        assert treatment["name"] == key
        assert treatment["variant"] == still["trials"][key]
        assert treatment["placement"] == still["geometry"][key]
        assert treatment["lens"] == still["lenses"][key]
        for name in ("shadow_sigma", "shadow_linear_loss", "sky_rgb_levels"):
            assert treatment[name] == control["treatment"][name]
        sp.run(
            FF
            + [
                "-i",
                str(root / "Budapest.mp4"),
                "-i",
                str(BASE),
                "-map",
                "0:v",
                "-map",
                "1:a",
                "-c",
                "copy",
                "-movflags",
                "+faststart",
                "-metadata",
                "comment=Original English, synthetic Budapest background, Seine F control audio.",
                str(CLIPS[key]),
            ],
            check=True,
        )
    audio = packet(BASE)
    for path in CLIPS.values():
        assert packet(path) == audio and same_clock(path), path
    print("Clocks, original English audio and treatments verified", flush=True)


def panel(image, key, crop=False):
    if crop:
        view = image[420:1080, 1280:1920]
    else:
        view = cv.resize(image, (960, 540), interpolation=cv.INTER_AREA)
    title = np.full((44, view.shape[1], 3), (37, 26, 16), np.uint8)
    color = (201, 229, 138) if key in TRIALS else (237, 228, 222)
    cv.putText(
        title, LABELS[key], (16, 29), cv.FONT_HERSHEY_SIMPLEX, 0.7, color, 1, cv.LINE_AA
    )
    return np.vstack([title, view])


def writer(name, h):
    return sp.Popen(
        FF
        + [
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"1920x{h}",
            "-r",
            "24",
            "-i",
            "-",
            "-i",
            str(BASE),
            "-map",
            "0:v",
            "-map",
            "1:a",
            "-c:a",
            "copy",
            "-c:v",
            "libx264",
            "-threads",
            "5",
            "-preset",
            "veryfast",
            "-crf",
            "14",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            name,
        ],
        stdin=sp.PIPE,
    )


def compare():
    caps = {key: cv.VideoCapture(str(path)) for key, path in CLIPS.items()}
    with writer("comparison.mp4", 1168) as full, writer("railing.mp4", 704) as close:
        try:
            for n in range(360):
                frames = {key: cap.read()[1] for key, cap in caps.items()}
                assert all(f.shape == (1080, 1920, 3) for f in frames.values()), n
                grid = [panel(f, key) for key, f in frames.items()]
                wide = np.vstack([np.hstack(grid[:2]), np.hstack(grid[2:])])
                detail = np.hstack(
                    [panel(frames[k], k, True) for k in ("V10Light", *TRIALS)]
                )
                full.stdin.write(wide.tobytes())
                close.stdin.write(detail.tobytes())
                if n in (0, 138, 140, 300, 359):
                    assert cv.imwrite(f"comparison-{n}.png", wide)
                    assert cv.imwrite(f"railing-{n}.png", detail)
        finally:
            full.stdin.close()
            close.stdin.close()
            for cap in caps.values():
                cap.release()
        assert full.wait() == close.wait() == 0
    for name in ("comparison.mp4", "railing.mp4"):
        assert packet(name) == packet(BASE) and same_clock(name)


if __name__ == "__main__":
    prepare()
    compare()
