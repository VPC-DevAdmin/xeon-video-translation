"""Review the matched V11 worker exports from the v11 directory."""

import hashlib
import json
import shutil
from pathlib import Path
from zipfile import ZipFile

import cv2 as cv
import numpy as np

from review_v7 import sheet

ROOT = Path(__file__).resolve().parent
STILLS = Path("stills")
LABELS = {
    "V10Light": "V10Mix-E2   /   Revised lighting",
    "V11A": "V11A   /   0 degrees",
    "V11B": "V11B   /   3 degrees",
    "V11C": "V11C   /   7 degrees",
    "SeineF": "Seine F",
}
TRIALS = list(LABELS)[1:-1]
TIMES = (0, 138, 300)


def image(key, n):
    return cv.imread(str(STILLS / f"{key}-{n}.png"))


def validate():
    data = json.loads((STILLS / "manifest.json").read_text())
    control = Path("../v10mix-e2-light")
    original = json.loads((control / "Budapest.scene.json").read_text())
    assert data["profile"] == original["profile"] and data["profile"]["scale"] == 1
    assert (
        data["control"] == original["treatment"]
        and data["control"]["name"] == "V10Mix-E2-Light"
    )
    assert data["source"] == original["analysis"]["source"]
    for path, sha in data["code"].items():
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == sha
    errors = {}
    for n in TIMES:
        entry = data["frames"][str(n)]
        assert entry["index"] == 437 + (2 * n + 1) * 25 // 48
        for key in LABELS:
            p = STILLS / f"{key}-{n}.png"
            assert hashlib.sha256(p.read_bytes()).hexdigest() == entry["images"][key]
            assert image(key, n).shape == (1080, 1920, 3)
        for key in TRIALS:
            a = image(key, n)[:375]
            ref = image("V10Light", n)[:375]
            assert cv.absdiff(a, ref).mean() < 0.05
    for key, p in (
        ("V10Light", control / "Budapest-English.mp4"),
        ("SeineF", Path("../v4/SeineF-English.mp4")),
    ):
        cap = cv.VideoCapture(str(p))
        assert cap.isOpened()
        errors[key] = {}
        for n in TIMES:
            ref = cv.cvtColor(image(key, n), cv.COLOR_BGR2GRAY)
            cap.set(cv.CAP_PROP_POS_FRAMES, max(0, n - 1))
            samples = {}
            for j in range(max(0, n - 1), n + 2):
                ok, frame = cap.read()
                assert ok
                samples[j] = round(
                    float(
                        cv.absdiff(cv.cvtColor(frame, cv.COLOR_BGR2GRAY), ref).mean()
                    ),
                    3,
                )
            assert min(samples, key=samples.get) == n and samples[n] < 2.5
            errors[key][n] = samples
        cap.release()
    Path("validation.json").write_text(json.dumps(errors, indent=2))
    print(errors)


def crop_grid(file, keys, x, y, w, h, ticks=TIMES):
    grid = []
    for n in ticks:
        row = []
        for key in keys:
            crop = image(key, n)[y : y + h, x : x + w]
            strip = np.full((40, w, 3), (37, 28, 16), dtype=np.uint8)
            label = {"V10Light": "V10Mix-E2 Light", "SeineF": "Seine F"}.get(key, key)
            cv.putText(
                strip,
                f"{label}    /    {n / 24:.2f} s",
                (10, 27),
                cv.FONT_HERSHEY_SIMPLEX,
                0.65,
                (240, 235, 220),
                1,
                cv.LINE_AA,
            )
            row.append(np.vstack((strip, crop)))
        grid.append(np.hstack(row))
    assert cv.imwrite(file, np.vstack(grid))


if __name__ == "__main__":
    validate()
    for key in TRIALS:
        cols = ("V10Light", key, "SeineF")
        sheet(
            f"{key}-compare.png",
            [(k, n, f"{LABELS[k]}   /   {n / 24:.2f} s") for n in TIMES for k in cols],
            3,
            800,
        )
        crop_grid(f"{key}-detail.png", cols, 1296, 430, 624, 650)
    sheet(
        "angles.png",
        [(k, n, f"{LABELS[k]}   /   {n / 24:.2f} s") for n in TIMES for k in TRIALS],
        3,
        704,
    )
    sheet("overview.png", [(k, 138, LABELS[k]) for k in TRIALS], 3, 640)
    crop_grid("posts.png", ["V10Light", *TRIALS], 1300, 432, 620, 648, [138])
    crop_grid("ornaments.png", TRIALS, 1274, 625, 366, 291)
    shutil.copyfile(ROOT / "viewer_v11.html", "index.html")
    with ZipFile("Budapest-V11.zip", "w") as z:
        for path in [
            Path("index.html"),
            Path("validation.json"),
            *STILLS.glob("*.png"),
            STILLS / "manifest.json",
            *Path(".").glob("*-compare.png"),
            *Path(".").glob("*-detail.png"),
            *map(Path, ("overview.png", "angles.png", "posts.png", "ornaments.png")),
        ]:
            z.write(path)
