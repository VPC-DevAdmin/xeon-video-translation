"""Verify uncompressed worker stills and build synchronized review sheets from v10/."""

import hashlib
import json
import shutil
from pathlib import Path
from zipfile import ZipFile

import cv2 as cv
import numpy as np

from edges_v9 import spread
from review import camera
from review_v7 import sheet

ROOT = Path(__file__).resolve().parent
FONT = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"
STILLS = Path("stills")
NAMES = ["V9b", "V10A", "V10B", "V10C", "V10D", "V10E", "V10Mix", "SeineF"]
TICKS = [0, 138, 300]


def check():
    manifest = json.loads((STILLS / "manifest.json").read_text())
    assert manifest["profile"]["scale"] == 1
    for source, digest in manifest["code"].items():
        assert hashlib.sha256((ROOT / source).read_bytes()).hexdigest() == digest
    results = {}
    for key in NAMES[:-1]:
        samples = []
        for n in TICKS:
            im = cv.imread(str(STILLS / f"{key}-{n}.png"), 0).astype("f")
            z, dx, dy = camera(((2 * n + 1) * 25 // 48) / 25)
            m = cv.getRotationMatrix2D((959.5, 539.5), 0, z)
            m[:, 2] += [dx, dy]
            aligned = cv.warpAffine(
                im, m, (1920, 1080), flags=cv.INTER_CUBIC | cv.WARP_INVERSE_MAP
            )
            # Fixed vertical edge profiles on the dome and the two towers.
            for x, y in ((192, 74), (264, 74), (1618, 211), (1126, 366)):
                samples.append(
                    spread(aligned[y - 4 : y + 5, x - 20 : x + 21], radius=15)
                )
        results.setdefault("architecture_median_px", {})[key] = round(
            float(np.nanmedian(samples)), 2
        )
    print(results)

    for n in TICKS:
        entry = manifest["frames"][str(n)]
        assert entry["index"] == 437 + (2 * n + 1) * 25 // 48
        for k in NAMES:
            path = STILLS / f"{k}-{n}.png"
            assert hashlib.sha256(path.read_bytes()).hexdigest() == entry["images"][k]
            assert cv.imread(str(path)).shape == (1080, 1920, 3)
    for key, video in (
        ("V9b", "../v9b/Budapest-English.mp4"),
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
        "Moderate focus",
        "Deep focus",
        "Source hands",
        "Edges and bloom",
        "Closer railing",
        "A + C + D",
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
    sheet("mix.png", [(k, 138, k) for k in (NAMES[0], "V10Mix", NAMES[-1])], 3, 640)
    boxes = {
        "V10A": (12, 10, 560, 380),
        "V10B": (1290, 60, 610, 410),
        "V10C": (575, 680, 750, 400),
        "V10D": (640, 58, 548, 432),
        "V10E": (0, 279, 545, 720),
        "V10Mix": (664, 58, 534, 436),
    }
    for key, box in boxes.items():
        assert cv.imwrite(f"{key}-detail.png", details(key, box))
    assert cv.imwrite("V10Mix-hands.png", details("V10Mix", (575, 680, 750, 400)))
    hand_rows = [
        details("V10Mix", (823, 792, 385, 224), [0]),
        details("V10Mix", (880, 735, 385, 224), [138]),
        details("V10Mix", (1030, 778, 385, 224), [300]),
    ]
    assert cv.imwrite("V10Mix-watch.png", np.vstack(hand_rows))
    shutil.copyfile(ROOT / "viewer_v10.html", "index.html")
    with ZipFile("Budapest-V10-stills.zip", "w") as archive:
        for path in [
            Path("index.html"),
            Path("validation.json"),
            *STILLS.glob("*.png"),
            STILLS / "manifest.json",
            Path("overview.png"),
            Path("mix.png"),
            *Path(".").glob("V10*.png"),
        ]:
            archive.write(path)
