"""Export matched delivery crops for the motion and focus review."""

import json
import subprocess as sp
from pathlib import Path

import cv2 as cv
import numpy as np

from review import BASE, FF, NAMES, packet, same_clock

FONT = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"


def pairs(rail=False):
    cmd = FF.copy()
    steps = []
    for i, k in enumerate(NAMES[1:]):
        pos = [(1040, 300), (1040, 238), (0, 394)][i]
        x, y = (0, 574) if rail else pos
        for j, p in enumerate((Path(".."), Path("."))):
            cmd += ["-i", str(p / (k + "-English.mp4"))]
            num = i * 2 + j
            lab = [
                "Budapest   /   Chain Bridge",
                "Prague   /   Charles Bridge",
                "London   /   Trafalgar Square",
            ][i]
            txt = f"{lab}      •      V{j + 1}"
            steps.append(
                f"[{num}:v]crop=880:320:{x}:{y},pad=880:360:0:40:color=0x0c141f,drawtext=fontfile='{FONT}':text='{txt}':x=21:y=9:fontsize=20:fontcolor=0xFFE1AD[c{num}]"
            )
    steps.append(
        "".join(f"[c{i}]" for i in range(6))
        + "xstack=inputs=6:layout=0_0|880_0|0_360|880_360|0_720|880_720[out]"
    )
    cmd += ["-filter_complex", ";".join(steps), "-map", "[out]"]
    if rail:
        sp.run(cmd + ["-frames:v", "1", "Rails.png"], check=True)
    else:
        sp.run(
            cmd
            + [
                "-map",
                "0:a",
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
                "Movement.mp4",
            ],
            check=True,
        )
        assert packet("Movement.mp4") == packet(BASE) and same_clock("Movement.mp4")


def detail():
    # Normalized sharpness on the upper rail band. Use a 3x3 denoising pass
    # to limit the effect of sensor grain in this diagnostic.
    rows = {}
    for city, y in zip(NAMES[1:], [642, 576, 658], strict=True):
        stats = []
        for folder in (Path(".."), Path(".")):
            dx = []
            for i in [0, 138, 300]:
                f = cv.imread(str(folder / f"{city}-{i}.png"), 0)[
                    y : y + 100, 15:435
                ].astype("f")
                f = cv.GaussianBlur(f, (3, 3), 0.78)
                dx.append(float((f - cv.GaussianBlur(f, (0, 0), 1.5)).std()))
            stats.append(round(float(np.mean(dx)), 3))
        rows[city] = stats
    print(rows)
    Path("rail-detail.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    pairs(True)
    detail()
    pairs()
