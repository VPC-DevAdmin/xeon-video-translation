"""Synchronized 10C and 10Mix review at delivery resolution."""

from pathlib import Path

import cv2 as cv
import numpy as np

from review_buda_evening import audit
from review_line2 import label
from review_wan06 import writer
from review_wan10 import FILES

if __name__ == "__main__":
    cv.setNumThreads(2)
    streams = [
        cv.VideoCapture(str(FILES[i]), cv.CAP_FFMPEG, [cv.CAP_PROP_N_THREADS, 2])
        for i in (3, 5)
    ]
    video = writer("10C-vs-10Mix", 1920, 1080, FILES[0])
    board = np.full((1080, 1920, 3), 20, "uint8")
    for n in range(360):
        for i, (src, title) in enumerate(
            zip(streams, ("10C    Common lens", "10Mix    Combined"), strict=True)
        ):
            ok, img = src.read()
            assert ok
            col = board[:, i * 960 : i * 960 + 960]
            if n == 0:
                label(col, title, 16, 30)
            col[42:582] = cv.resize(img, (960, 540), interpolation=cv.INTER_AREA)
            col[588:, :480] = img[75:567, 40:520]
            col[588:, 480:] = img[111:603, 1440:]
        video.stdin.write(board.tobytes())
        if n == 192:
            cv.imwrite("10C-vs-10Mix.png", board)
    video.stdin.close()
    assert video.wait() == 0 and audit(Path("10C-vs-10Mix.mp4")) == audit(FILES[0])
