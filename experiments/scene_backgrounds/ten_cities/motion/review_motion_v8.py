"""Synchronize original-English comparisons from the v8/mix review directory."""

import json
import subprocess as sp
from pathlib import Path

import cv2 as cv

from comparisons import FONT
from review import BASE, FF, REF, packet, same_clock

OLD = Path("../../v7/angle")
CLIPS = {
    "V7Mix70Angle": OLD / "Budapest-English.mp4",
    "V8Mix": Path("Budapest-English.mp4"),
    "Seine F": BASE,
}


def verify():
    old = json.loads((OLD / "Budapest.scene.json").read_text())
    job = json.loads(Path("Budapest.scene.json").read_text())
    assert old["profile"] == job["profile"] and job["profile"]["scale"] == 1
    assert job["treatment"]["trials"] == "ABCD"
    for k in ("analysis", "start", "windows", "detail", "restoration"):
        assert job[k] == old[k] == REF[k]
    for k in ("plate_sha256", "depth_sha256"):
        assert old[k] == job[k]
    for p in CLIPS.values():
        assert same_clock(p) and packet(p) == packet(BASE)


def compare(slow=False, *, clips=CLIPS, titles=None):
    args = FF.copy()
    filters = []
    for i, (key, path) in enumerate(clips.items()):
        args += ["-i", str(path)]
        x = 10 if i == 2 else 0
        title = (
            titles
            or [
                "V7Mix70Angle    /    Control",
                "V8Mix    /    Budapest",
                "Seine F    /    Benchmark",
            ]
        )[i]
        color = "0x96efca" if i == 1 else "0xe1e6ef"
        if slow:
            filters.append(f"[{i}:v]crop=784:488:{540 + x}:592,setpts=2*PTS[panel{i}]")
        else:
            filters.extend(
                [
                    f"[{i}:v]split=3[w{i}][h{i}][p{i}]",
                    f"[w{i}]scale=640:360:flags=lanczos[wide{i}]",
                    f"[h{i}]crop=784:490:{540 + x}:590,scale=640:400:flags=lanczos,pad=640:408:0:8:color=0x101c25[hand{i}]",
                    f"[p{i}]crop=640:250:{604 + x}:74,pad=640:258:0:8:color=0x101c25[head{i}]",
                    f"[wide{i}][head{i}][hand{i}]vstack=inputs=3[panel{i}]",
                ]
            )
        if slow:
            title = key + "     /     0.5x"
        filters.append(
            f"[panel{i}]pad=iw:ih+54:0:54:color=0x101c25,drawtext=fontfile='{FONT}':text='{title}':fontsize=22:fontcolor={color}:x=20:y=14[v{i}]"
        )
    filters.append("[v0][v1][v2]hstack=inputs=3,setsar=1[grid]")
    target = "hands-half-speed.mp4" if slow else "comparison.mp4"
    args += ["-filter_complex", ";".join(filters), "-map", "[grid]"]
    args += ["-an", "-r", "12"] if slow else ["-map", "1:a", "-c:a", "copy"]
    sp.run(
        args
        + [
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "13",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            target,
        ],
        check=True,
    )
    if not slow:
        assert same_clock(target) and packet(target) == packet(BASE)
    stream = cv.VideoCapture(target)
    assert stream.get(cv.CAP_PROP_FRAME_COUNT) == 360 and stream.get(
        cv.CAP_PROP_FPS
    ) == (12 if slow else 24)
    stream.release()


if __name__ == "__main__":
    verify()
    compare()
    compare(True)
