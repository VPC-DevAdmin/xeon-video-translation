"""Run from wan-b-09 after fetching the four XE7740 jobs."""

from pathlib import Path

import cv2 as cv
import numpy as np

from review_line2 import label
from review_wan08 import review

KEYS = ["08Mix", "09A", "09B", "09C", "09Mix"]
TITLES = [
    "08Mix    Baseline",
    "09A    Palace",
    "09B    Bridge",
    "09C    Hillside",
    "09Mix    Combined",
]
FILES = [Path("../wan-b-08/Budapest-08Mix-English.mp4")] + [
    Path(f"Budapest-{key}-English.mp4") for key in KEYS[1:]
]
DIGEST = "d477d73610c3737e610c735e9ecbce6e50c55687476f67417dbd3016ee990ff4"


def crop_comparison():
    # Same field of view per column. Use only the isolated treatment
    # in each row so that adjacent changes cannot affect the assessment.
    still = cv.resize(
        cv.imread("reference.png"), (1920, 1080), interpolation=cv.INTER_CUBIC
    )
    control = cv.imread("08Mix-8s.png")
    board = np.full((902, 1728, 3), 22, np.uint8)
    for col, title in enumerate(
        ["Reference still", "08Mix     Baseline", "09     Isolated tests"]
    ):
        label(board, title, col * 576 + 12, 31)
    for row, (title, x, y) in enumerate(
        [
            ("09A    Palace", 24, 35),
            ("09B    Chain Bridge", 1344, 141),
            ("09C    Hillside", 142, 191),
        ]
    ):
        top = 44 + row * 286
        label(board, title, 12, top + 28)
        trial = cv.imread(KEYS[row + 1] + "-8s.png")
        for j, img in enumerate([still, control, trial]):
            board[top + 36 : top + 282, j * 576 : j * 576 + 576] = img[
                y : y + 246, x : x + 576
            ]
    cv.imwrite("Isolated.png", board)


if __name__ == "__main__":
    review(
        keys=KEYS,
        titles=TITLES,
        files=FILES,
        digest=DIGEST,
        fields=("wan06", "wan07", "wan08"),
        assets=("wan07_city.py", "wan08_city.py"),
        workers=None,
        baseline_folder="Mix2",
    )
    crop_comparison()
    Path("Review.html").write_bytes(
        Path(__file__).with_name("wan09_review.html").read_bytes()
    )
