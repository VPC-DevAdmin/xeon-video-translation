"""Verify uncompressed worker stills and build synchronized review sheets from v7/."""

import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parent
FONT = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"
STILLS = Path("stills")
NAMES = ["V6D6", "V7A", "V7B", "V7C", "V7D", "V7Mix", "SeineF"]
TICKS = [0, 138, 300]


def check():
    manifest = json.loads((STILLS / "manifest.json").read_text())
    assert manifest["profile"]["scale"] == 1
    results = {}
    for n in TICKS:
        entry = manifest["frames"][str(n)]
        assert entry["index"] == 437 + (2 * n + 1) * 25 // 48
        for k in NAMES:
            path = STILLS / f"{k}-{n}.png"
            assert hashlib.sha256(path.read_bytes()).hexdigest() == entry["images"][k]
            assert cv.imread(str(path)).shape == (1080, 1920, 3)
    for key, video in (
        ("V6D6", "../v6/D6/Budapest-English.mp4"),
        ("SeineF", "../v4/SeineF-English.mp4"),
    ):
        stream = cv.VideoCapture(video)
        assert stream.isOpened()
        results[key] = {}
        for n in TICKS:
            ref = cv.imread(str(STILLS / f"{key}-{n}.png"), 0).astype("f")
            start = max(0, n - 1)
            stream.set(cv.CAP_PROP_POS_FRAMES, start)
            errors = {}
            for index in range(start, n + 2):
                ok, frame = stream.read()
                assert ok
                errors[index] = float(
                    np.abs(ref - cv.cvtColor(frame, cv.COLOR_BGR2GRAY)).mean()
                )
            assert min(errors, key=errors.get) == n and errors[n] < 2.5
            results[key][n] = errors
        stream.release()
    Path("validation.json").write_text(json.dumps(results, indent=2))


def sheet(path, items, columns, width):
    cmd = ["ffmpeg", "-nostdin", "-loglevel", "error", "-y"]
    steps = []
    layout = []
    height = width * 9 // 16
    for j, (key, n, label) in enumerate(items):
        cmd += ["-i", str(STILLS / f"{key}-{n}.png")]
        steps.append(
            f"[{j}:v]scale={width}:{height}:flags=lanczos,pad={width + 8}:{height + 50}:4:46:color=0x101C25,drawtext=fontfile='{FONT}':text='{label}':fontcolor=0xEEF3F6:fontsize=20:x=15:y=12[c{j}]"
        )
        layout.append(f"{(j % columns) * (width + 8)}_{(j // columns) * (height + 50)}")
    steps.append(
        "".join(f"[c{i}]" for i in range(len(items)))
        + f"xstack=inputs={len(items)}:layout="
        + "|".join(layout)
        + "[out]"
    )
    subprocess.run(
        cmd
        + ["-filter_complex", ";".join(steps), "-map", "[out]", "-frames:v", "1", path],
        check=True,
    )


if __name__ == "__main__":
    check()
    for key in NAMES[1:-1]:
        sheet(
            f"{key}-compare.png",
            [
                (k, n, f"{k}    /    {n / 24:.2f} s")
                for n in TICKS
                for k in ("V6D6", key, "SeineF")
            ],
            3,
            768,
        )
    sheet(
        "overview.png",
        [
            (key, 138, label)
            for key, label in zip(
                NAMES[:6],
                [
                    "V6D6   /   Previous Budapest",
                    "V7A   /   Promenade",
                    "V7B   /   Focus",
                    "V7C   /   Skylight and shadows",
                    "V7D   /   Sleeve edges",
                    "V7Mix   /   Combined",
                ],
                strict=True,
            )
        ],
        2,
        704,
    )
    shutil.copyfile(ROOT / "viewer_v7.html", "index.html")
