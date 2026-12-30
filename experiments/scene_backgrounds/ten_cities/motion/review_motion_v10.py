"""Matched V9b / E2 + Mix / Seine F deliveries, plus the light-only A/B."""

import json
import subprocess as sp
from pathlib import Path

from comparisons import FONT
from review import BASE, FF, REF, packet, same_clock
from review_motion_v8 import compare

CONTROL = Path("../v10mix-e2")
CLIPS = {
    "V9b": Path("../v9b/Budapest-English.mp4"),
    "E2 + Mix": Path("Budapest-English.mp4"),
    "Seine F": BASE,
}


def check():
    path = Path("Budapest.scene.json")
    a, b = [json.loads(p.read_text()) for p in (CONTROL / path, path)]
    for k in ("analysis", "detail", "windows", "start", "restoration"):
        assert a[k] == b[k] == REF[k]
    for k in ("plate_sha256", "depth_sha256", "profile"):
        assert a[k] == b[k]
    assert b["profile"]["scale"] == 1
    assert b["treatment"]["variant"] == {
        "optics": "E2",
        "edge": 1.0,
        "native_hands": True,
    }
    for path in [*CLIPS.values(), CONTROL / "Budapest-English.mp4"]:
        assert same_clock(path) and packet(path) == packet(BASE)


def lighting():
    filters = []
    for i, title in enumerate(
        ("E2 + Mix    /    Original", "E2 + Mix    /    Rail shadow and cool fill")
    ):
        filters += [
            f"[{i}:v]split=3[a{i}][b{i}][c{i}]",
            f"[a{i}]scale=960:540:flags=lanczos,pad=960:590:0:50:color=0x101c25,drawtext=fontfile='{FONT}':text='{title}':fontsize=22:fontcolor=white:x=16:y=11[w{i}]",
            f"[b{i}]crop=480:480:804:64[h{i}]",
            f"[c{i}]crop=400:400:1140:468,scale=480:480:flags=lanczos[r{i}]",
            f"[h{i}][r{i}]hstack,pad=960:490:0:10:color=0x101c25[d{i}]",
            f"[w{i}][d{i}]vstack[v{i}]",
        ]
    filters.append("[v0][v1]hstack,setsar=1[o]")
    sp.run(
        FF
        + [
            "-i",
            str(CONTROL / "Budapest-English.mp4"),
            "-i",
            "Budapest-English.mp4",
            "-filter_complex",
            ";".join(filters),
            "-map",
            "[o]",
            "-map",
            "1:a",
            "-c:a",
            "copy",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-preset",
            "fast",
            "-crf",
            "13",
            "-movflags",
            "+faststart",
            "lighting.mp4",
        ],
        check=True,
    )
    assert same_clock("lighting.mp4") and packet("lighting.mp4") == packet(BASE)


if __name__ == "__main__":
    check()
    compare(
        clips=CLIPS,
        titles=[
            "V9b    /    Control",
            "E2 + Mix    /    Revised lighting",
            "Seine F    /    Benchmark",
        ],
    )
    lighting()
    for name in ("comparison", "lighting"):
        sp.run(
            FF + ["-ss", "5.75", "-i", name + ".mp4", "-frames:v", "1", name + ".png"],
            check=True,
        )
