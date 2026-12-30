"""Run inside v19. Match V18's delivery encoding and verify source identity."""

import json
import subprocess as sp
import sys
from pathlib import Path

from profiles import VARIANTS, profile

BASE = Path("../v18/V18AB-English.mp4")
FF = ["ffmpeg", "-nostdin", "-v", "error", "-y"]
ENC = [
    "-c:v",
    "libx264",
    "-preset",
    "fast",
    "-crf",
    "13",
    "-pix_fmt",
    "yuv420p",
    "-colorspace",
    "bt709",
    "-color_primaries",
    "bt709",
    "-color_trc",
    "bt709",
]


def audio(path):
    return sp.check_output(
        FF + ["-i", path, "-map", "0:a", "-c", "copy", "-f", "hash", "-"]
    )


def verify(path):
    v, a = json.loads(
        sp.check_output(
            ["ffprobe", "-v", "error", "-show_streams", "-of", "json", path]
        )
    )["streams"]
    assert (v["width"], v["height"], int(v["nb_frames"]), v["avg_frame_rate"]) == (
        1920,
        1080,
        360,
        "24/1",
    )
    assert float(v["duration"]) == float(a["duration"]) == 15
    assert audio(path) == audio(BASE)


if __name__ == "__main__":
    base = json.loads(Path("../v18/V18AB.scene.json").read_text())
    for name in sys.argv[1:] or VARIANTS:
        audit = json.loads(Path(name + ".scene.json").read_text())
        assert audit == {
            **base,
            "scene": name,
            "profile": profile(base["profile"], name),
        }
        dest = name + "-English.mp4"
        sp.run(
            FF
            + [
                "-i",
                name + ".mp4",
                "-i",
                BASE,
                "-map",
                "0:v",
                "-map",
                "1:a",
                "-vf",
                "fps=24",
                *ENC,
                "-c:a",
                "copy",
                "-movflags",
                "+faststart",
                "-metadata",
                "comment=Original English presentation with generated London background",
                dest,
            ],
            check=True,
        )
        verify(dest)
        print(dest, flush=True)
