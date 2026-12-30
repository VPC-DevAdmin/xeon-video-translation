"""Check mounting geometry and export matched stills from v10e2/."""

import hashlib
import json
import shutil
from pathlib import Path
from zipfile import ZipFile

import cv2 as cv
import numpy as np

from review_v7 import sheet
from review_v10 import STILLS, TICKS, details

ROOT = Path(__file__).resolve().parent
OLD = Path("../v10/stills")


def verify():
    data = json.loads((STILLS / "manifest.json").read_text())
    old = json.loads((OLD / "manifest.json").read_text())
    assert data["profile"] == old["profile"] and data["profile"]["scale"] == 1
    assert data["source"] == old["source"] and data["plate"] == old["plate"]
    for file, sha in data["code"].items():
        assert hashlib.sha256((ROOT / file).read_bytes()).hexdigest() == sha
    for n in TICKS:
        a = data["frames"][str(n)]
        b = old["frames"][str(n)]
        assert a["index"] == b["index"] == 437 + (2 * n + 1) * 25 // 48
        prev = OLD / f"V10E-{n}.png"
        assert hashlib.sha256(prev.read_bytes()).hexdigest() == b["images"]["V10E"]
        shutil.copyfile(prev, STILLS / prev.name)
        for key, sha in a["images"].items():
            path = STILLS / f"{key}-{n}.png"
            assert hashlib.sha256(path.read_bytes()).hexdigest() == sha
            assert cv.imread(str(path)).shape == (1080, 1920, 3)
            if key in ("SeineF", "V9b", "V10A"):
                old_image = cv.imread(str(OLD / path.name))
                assert cv.absdiff(old_image, cv.imread(str(path))).mean() < 0.05, key
    print("Matched English source, framing, controls and image hashes")


def feet():
    # Show corresponding bases at native scale, keeping the paving visible.
    rows = []
    for key, label, x in (
        ("V10E", "Original E", 1358),
        ("V10E2", "E2", 1434),
        ("V10E3", "E3", 1358),
    ):
        im = cv.imread(str(STILLS / f"{key}-138.png"))
        cap = np.full((40, 480, 3), (37, 28, 16), np.uint8)
        cv.putText(
            cap,
            label,
            (12, 28),
            cv.FONT_HERSHEY_SIMPLEX,
            0.72,
            (243, 238, 227),
            1,
            cv.LINE_AA,
        )
        rows.append(np.vstack((cap, im[712:, x : x + 480])))
    assert cv.imwrite("mounting.png", np.hstack(rows))


if __name__ == "__main__":
    verify()
    feet()
    for key in ("V10E2", "V10E3"):
        sheet(
            f"{key}-benchmarks.png",
            [
                (k, n, f"{k}   /   {n / 24:.2f} s")
                for n in TICKS
                for k in ("V9b", key, "SeineF")
            ],
            3,
            736,
        )
        assert cv.imwrite(f"{key}-crop.png", details(key, (1360, 558, 546, 522)))
    sheet(
        "distance.png",
        [
            (k, 138, label)
            for k, label in [
                ("V10A", "A    /    Original viewpoint"),
                ("V10E", "E    /    Original railing test"),
                ("V10E2", "E2    /    Moderate move"),
                ("V10E3", "E3    /    Close move"),
            ]
        ],
        2,
        832,
    )
    sheet(
        "compare.png",
        [
            (k, n, f"{k}   /   {n / 24:.2f} s")
            for n in TICKS
            for k in ("V10E", "V10E2", "V10E3")
        ],
        3,
        768,
    )
    with ZipFile("Budapest-reframed.zip", "w") as out:
        for path in [
            *STILLS.glob("*.png"),
            STILLS / "manifest.json",
            Path("distance.png"),
            Path("mounting.png"),
            Path("compare.png"),
            *Path(".").glob("V10E*.png"),
        ]:
            out.write(path)
