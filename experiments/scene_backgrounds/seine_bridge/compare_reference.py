"""Compare scene movement at native elapsed times with neither dialogue track."""

import json
import subprocess as sp
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
from review_seine import FF, header


def compare(ref):
    title = np.hstack(
        [
            header(960, "Supplied clip   /   8 seconds"),
            header(960, "Seine B   /   First 8 seconds"),
        ]
    )
    cv.imwrite("comparison-header.png", title)
    graph = (
        "[0:v]fps=24,scale=960:540,setsar=1[a];"
        "[1:v]scale=960:540,setsar=1[b];"
        "[a][b]hstack=shortest=1[ab];"
        "[2:v]setsar=1[top];[top][ab]vstack=shortest=1[out]"
    )
    output = "Reference-SeineB.mp4"
    sp.run(
        FF
        + [
            "-i",
            str(ref),
            "-i",
            "SeineB-English.mp4",
            "-loop",
            "1",
            "-framerate",
            "24",
            "-i",
            "comparison-header.png",
            "-filter_complex",
            graph,
            "-map",
            "[out]",
            "-an",
            "-frames:v",
            "192",
            "-c:v",
            "libx264",
            "-crf",
            "14",
            "-preset",
            "fast",
            "-pix_fmt",
            "yuv420p",
            "-colorspace",
            "bt709",
            "-movflags",
            "+faststart",
            output,
        ],
        check=True,
    )
    meta = json.loads(
        sp.check_output(
            ["ffprobe", "-v", "error", "-of", "json", "-show_streams", output]
        )
    )
    (video,) = meta["streams"]
    assert video["nb_frames"] == "192" and float(video["duration"]) == 8


if __name__ == "__main__":
    compare(Path(sys.argv[1]))
