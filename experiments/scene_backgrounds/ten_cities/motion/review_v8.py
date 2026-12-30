"""Verify uncompressed worker stills and build synchronized review sheets from v8/."""

import hashlib
import json
import shutil
from pathlib import Path
from zipfile import ZipFile

import cv2 as cv
import numpy as np

from review_v7 import sheet

ROOT = Path(__file__).resolve().parent
FONT = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"
STILLS = Path("stills")
NAMES = ["V7Mix70Angle", "V8A", "V8B", "V8C", "V8D", "V8E", "V8Mix", "SeineF"]
TICKS = [0, 138, 300]


def check():
    manifest = json.loads((STILLS / "manifest.json").read_text())
    assert manifest["profile"]["scale"] == 1
    results = {}
    for n in TICKS:
        entry = manifest["frames"][str(n)]
        assert entry["index"] == 437 + (2 * n + 1) * 25 // 48
        for k in NAMES:
            path = STILLS / f"{k}-{n}.png"
            assert hashlib.sha256(path.read_bytes()).hexdigest() == entry["images"][k]
            assert cv.imread(str(path)).shape == (1080, 1920, 3)
    for key, video in (
        ("V7Mix70Angle", "../v7/angle/Budapest-English.mp4"),
        ("SeineF", "../v4/SeineF-English.mp4"),
    ):
        stream = cv.VideoCapture(video)
        assert stream.isOpened()
        results[key] = {}
        for n in TICKS:
            ref = cv.imread(str(STILLS / f"{key}-{n}.png"), 0).astype("f")
            start = max(0, n - 1)
            stream.set(cv.CAP_PROP_POS_FRAMES, start)
            errors = {}
            for index in range(start, n + 2):
                ok, frame = stream.read()
                assert ok
                errors[index] = float(
                    np.abs(ref - cv.cvtColor(frame, cv.COLOR_BGR2GRAY)).mean()
                )
            assert min(errors, key=errors.get) == n and errors[n] < 2.5
            results[key][n] = errors
        stream.release()
    Path("validation.json").write_text(json.dumps(results, indent=2))


def details(key, box, ticks=TICKS):
    x, y, w, h = box
    rows = []
    for n in ticks:
        row = []
        for k in (NAMES[0], key, NAMES[-1]):
            off = x + (10 if k == NAMES[-1] else 0)
            im = cv.imread(str(STILLS / f"{k}-{n}.png"))
            label = np.full((38, w, 3), (37, 28, 16), np.uint8)
            cv.putText(
                label,
                f"{k}   /   {n / 24:.2f} s",
                (10, 26),
                cv.FONT_HERSHEY_SIMPLEX,
                0.59,
                (240, 235, 220),
                1,
                cv.LINE_AA,
            )
            row.append(np.vstack([label, im[y : y + h, off : off + w]]))
        rows.append(np.hstack(row))
    return np.vstack(rows)


if __name__ == "__main__":
    check()
    labels = [
        "Control",
        "Sleeves",
        "Skylight",
        "Shadows",
        "Hand focus",
        "Railing",
        "A through D",
        "Benchmark",
    ]
    for key in NAMES[1:-1]:
        sheet(
            f"{key}-compare.png",
            [
                (k, n, f"{k}    /    {n / 24:.2f} s")
                for n in TICKS
                for k in (NAMES[0], key, NAMES[-1])
            ],
            3,
            768,
        )
    sheet(
        "overview.png",
        [
            (k, 138, f"{k}    /    {label}")
            for k, label in zip(NAMES, labels, strict=True)
        ],
        2,
        704,
    )
    sheet("mix.png", [(k, 138, k) for k in (NAMES[0], "V8Mix", NAMES[-1])], 3, 640)
    boxes = {
        "V8A": (1208, 565, 284, 345),
        "V8B": (623, 64, 599, 451),
        "V8C": (672, 884, 542, 196),
        "V8D": (553, 643, 742, 437),
        "V8E": (1431, 491, 472, 500),
        "V8Mix": (690, 64, 465, 430),
    }
    for key, box in boxes.items():
        assert cv.imwrite(f"{key}-detail.png", details(key, box))
    regions = [
        (1208, 563, 370, 277),
        (746, 61, 370, 162),
        (691, 907, 370, 173),
        (943, 703, 370, 253),
        (1455, 509, 370, 309),
    ]
    assert cv.imwrite(
        "detail.png",
        np.vstack(
            [details(k, b, [138]) for k, b in zip(NAMES[1:6], regions, strict=True)]
        ),
    )
    shutil.copyfile(ROOT / "viewer_v8.html", "index.html")
    with ZipFile("Budapest-V8-stills.zip", "w") as archive:
        for path in [
            Path("index.html"),
            Path("validation.json"),
            *STILLS.glob("*.png"),
            STILLS / "manifest.json",
            *Path(".").glob("*.png"),
        ]:
            archive.write(path)
