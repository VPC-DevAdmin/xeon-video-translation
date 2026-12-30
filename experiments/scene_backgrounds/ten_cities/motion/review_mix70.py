"""Review three English deliveries at their native 24 fps on one clock."""

import json
import subprocess as sp
import sys
from pathlib import Path

import cv2 as cv
import numpy as np

from comparisons import FONT
from review import BASE, FF, REF, camera, packet, same_clock
from review_glimmer import power
from verify import digest

CLIPS = {
    "V6D6": Path("../../v6/D6/Budapest-English.mp4"),
    "V7Mix70": Path("Budapest-English.mp4"),
    "Seine F": BASE,
}


def verify():
    old = json.loads(Path("../../v6/D6/Budapest.scene.json").read_text())
    job = json.loads(Path("Budapest.scene.json").read_text())
    assert job["profile"] == old["profile"] and job["profile"]["scale"] == 1
    assert job["treatment"] == {
        "name": "V7Mix70",
        "choices": "ABCD",
        "hand_defocus": 0.7,
    }
    for k in ("analysis", "start", "detail", "windows", "restoration"):
        assert job[k] == old[k] == REF[k]
    for file, sha in job["source_assets"].items():
        if file in ("film.py", "trial.txt") or file not in old["source_assets"]:
            folder = Path(".") if file == "trial.txt" else Path("worker")
            assert digest(folder / file) == sha, file
        else:
            assert old["source_assets"][file] == sha, file
    for clip in CLIPS.values():
        assert same_clock(clip) and packet(clip) == packet(BASE)


def comparison():
    cmd = FF.copy()
    steps = []
    for i, (key, path) in enumerate(CLIPS.items()):
        cmd += ["-i", str(path)]
        x = 10 if key == "Seine F" else 0
        title = [
            "V6D6    /    Budapest",
            "V7Mix    /    70% hand defocus",
            "Seine F    /    Benchmark",
        ][i]
        steps.extend(
            [
                f"[{i}:v]split=3[w{i}][h{i}][p{i}]",
                f"[w{i}]scale=640:360:flags=lanczos,pad=640:408:0:48:color=0x101c25,drawtext=fontfile='{FONT}':text='{title}':expansion=none:fontsize=21:fontcolor=0xffdc98:x=18:y=12[wide{i}]",
                f"[h{i}]crop=640:416:{590 + x}:664,pad=640:424:0:8:color=0x101c25[hand{i}]",
                f"[p{i}]crop=640:300:{x}:530,pad=640:308:0:8:color=0x101c25[post{i}]",
                f"[wide{i}][hand{i}][post{i}]vstack=inputs=3[v{i}]",
            ]
        )
    steps.append("[v0][v1][v2]hstack=inputs=3,setsar=1[grid]")
    target = "Budapest-v7-comparison.mp4"
    sp.run(
        cmd
        + [
            "-filter_complex",
            ";".join(steps),
            "-map",
            "[grid]",
            "-map",
            "1:a",
            "-c:a",
            "copy",
            "-c:v",
            "libx264",
            "-crf",
            "14",
            "-preset",
            "fast",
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


def examine(key, path):
    cap = cv.VideoCapture(str(path))
    # Stabilize static features by undoing the known common camera transform.
    # Use separate regions for each barrier and sample only visible water.
    zones = {
        "V6D6": (65, 605, 82, 250),
        "V7Mix70": (182, 624, 86, 234),
        "Seine F": (280, 578, 86, 252),
    }
    regions = {
        "rail": zones[key],
        "left_water": (329, 617, 52, 44),
        "right_water": (1503, 617, 51, 44),
    }
    if key == "Seine F":
        regions.update(left_water=(324, 471, 52, 44), right_water=(1430, 471, 51, 44))
    crops = {k: [] for k in regions}
    motion = []
    prev = None
    for n in range(360):
        ok, frame = cap.read()
        assert ok
        y = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        z, dx, dy = camera(int((n + 0.5) * 25 / 24) / 25)
        m = cv.getRotationMatrix2D((959.5, 539.5), 0, z)
        m[:, 2] += [dx, dy]
        for k, (x0, y0, w, h) in regions.items():
            mat = m.copy()
            mat[:, 2] += mat[:, :2] @ np.float64([x0, y0])
            crops[k].append(
                cv.warpAffine(
                    y, mat, (w, h), flags=cv.INTER_CUBIC | cv.WARP_INVERSE_MAP
                )
            )
        x = 10 if key == "Seine F" else 0
        parts = [
            y[672:1058, 560 + x : 1260 + x],
            y[185:380, 834 + x : 978 + x],
            y[61:179, 774 + x : 1033 + x],
        ]
        if prev is not None:
            motion.append(
                [cv.absdiff(a, b).mean() for a, b in zip(parts, prev, strict=True)]
            )
        prev = parts
    cap.release()
    result = {}
    for k, values in crops.items():
        region = np.float32(values)
        delta = np.abs(np.diff(region, axis=0)).mean((1, 2))
        result[k] = dict(
            power(region),
            mean_step=float(delta.mean()),
            max_step=float(delta.max()),
            peak_frame=int(1 + delta.argmax()),
        )
    for k, steps in zip(
        ("gesture", "face", "crown"), np.transpose(motion), strict=True
    ):
        result[k] = {
            "median_step": float(np.median(steps)),
            "max_step": float(steps.max()),
            "peak_frame": int(1 + steps.argmax()),
        }
    return result, np.array(motion)


if __name__ == "__main__":
    if "compare" in sys.argv:
        comparison()
    else:
        verify()
        scores = {}
        changes = []
        for k, v in CLIPS.items():
            scores[k], delta = examine(k, v)
            changes.append(delta)
        for j, name in enumerate(("gesture", "face", "crown")):
            scores[name + "_step_correlation"] = np.corrcoef(
                [v[:, j] for v in changes]
            ).tolist()
        Path("stability.json").write_text(json.dumps(scores, indent=2))
