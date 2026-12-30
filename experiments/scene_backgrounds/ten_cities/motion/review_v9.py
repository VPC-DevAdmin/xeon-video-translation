"""Matched 15 s and native-scale crop comparison. Run in the V9 output folder."""

import json
import subprocess as sp
from pathlib import Path

from comparisons import FONT
from review import BASE, FF, packet, same_clock

OLD = Path("../v8/mix")
NEW = Path(".")


def compare(continuous=False):
    old = Path("../v9") if continuous else OLD
    a, b = ("V9", "V9b") if continuous else ("V8Mix", "V9")
    args = FF.copy()
    filters = []
    original = json.loads((old / "Budapest.scene.json").read_text())
    current = json.loads((NEW / "Budapest.scene.json").read_text())
    for k in ("profile", "start", "analysis", "detail", "windows", "restoration"):
        assert current[k] == original[k], k
    assert current["profile"]["scale"] == 1
    for i, (folder, label) in enumerate(
        [(old, f"{a}   /   Previous"), (NEW, f"{b}   /   Revised")]
    ):
        path = folder / "Budapest-English.mp4"
        assert same_clock(path) and packet(path) == packet(BASE)
        args += ["-i", str(path)]
        color = "0x90f4cc" if i else "0xe4ebf0"
        details = (
            [
                f"[p{i}]crop=320:164:20:754,scale=960:492:flags=lanczos[detail{i}]",
            ]
            if continuous
            else [
                f"[p{i}]crop=504:594:0:486,scale=414:488:flags=lanczos,pad=418:488:0:0:color=0x101c25[post{i}]",
                f"[h{i}]crop=542:488:770:592[watch{i}]",
                f"[post{i}][watch{i}]hstack=inputs=2,pad=960:492:0:4:color=0x101c25[detail{i}]",
            ]
        )
        split = f"split=2[w{i}][p{i}]" if continuous else f"split=3[w{i}][p{i}][h{i}]"
        filters.extend(
            [
                f"[{i}:v]{split}",
                f"[w{i}]scale=960:540:flags=lanczos,pad=960:588:0:48:color=0x101c25,drawtext=fontfile='{FONT}':text='{label}':fontcolor={color}:fontsize=22:x=18:y=11[wide{i}]",
                *details,
                f"[wide{i}][detail{i}]vstack=inputs=2[panel{i}]",
            ]
        )
    filters.append("[panel0][panel1]hstack=inputs=2,setsar=1[grid]")
    target = f"{a}-vs-{b}.mp4"
    sp.run(
        args
        + [
            "-filter_complex",
            ";".join(filters),
            "-map",
            "[grid]",
            "-map",
            "1:a",
            "-c:a",
            "copy",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "14",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            target,
        ],
        check=True,
    )
    assert same_clock(target) and packet(target) == packet(BASE)
    for n in (0, 138, 300):
        sp.run(
            FF
            + ["-ss", str(n / 24), "-i", target, "-frames:v", "1", f"compare-{n}.png"],
            check=True,
        )


if __name__ == "__main__":
    compare()
