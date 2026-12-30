"""Frame-locked two-up exports using the candidate's soundtrack."""

import sys
from pathlib import Path

import cv2 as cv
import numpy as np

from review_line2 import label, run
from review_wan05 import FF, FILES, NAMES, TESTS


def pair(key):
    idx = TESTS.index(key)
    band = np.full((48, 1920, 3), 22, "uint8")
    label(band, NAMES[0], 20, 32)
    label(band, NAMES[idx], 980, 32)
    dest = Path(f"Wan03-vs-05{key}.mp4")
    title = dest.with_suffix(".png")
    cv.imwrite(str(title), band)
    run(
        *FF,
        "-i",
        FILES[0],
        "-i",
        FILES[idx],
        "-i",
        title,
        "-filter_complex",
        "[0:v]scale=960:540:flags=area[l];[1:v]scale=960:540:flags=area[r];[l][r]hstack,pad=1920:588:0:48[ab];[ab][2:v]overlay=0:0:repeatlast=1[out]",
        "-map",
        "[out]",
        "-map",
        "1:a",
        "-c:a",
        "copy",
        "-c:v",
        "libx264",
        "-threads",
        "5",
        "-crf",
        "14",
        "-preset",
        "veryfast",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        dest,
    )
    title.unlink()
    info = run(
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=nb_frames,duration",
        "-of",
        "csv=p=0",
        dest,
    )
    assert info.strip() == b"15.000000,360", info
    print(key, flush=True)


if __name__ == "__main__":
    for name in sys.argv[1:] or TESTS[1:]:
        pair(name)
