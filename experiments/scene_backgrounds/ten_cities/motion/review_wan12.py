"""Matched 24 Hz river review. Run from wan-b-12 beside wan-b-11."""

import hashlib
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from review_buda_evening import audit
from review_line2 import label
from review_wan06 import writer
from review_wan07 import masters

KEYS = ["11Mix", "12A", "12B", "12C", "12D", "12E", "12Mix"]
LABELS = [
    "11Mix   Baseline",
    "12A   Reflection strength",
    "12B   Shorter crests",
    "12C   Crossing waves",
    "12D   Surface slope",
    "12E   Seine transfer",
    "12Mix   Combined",
    "Seine F   Benchmark",
]
FILES = [Path("../wan-b-11/Budapest-11Mix-English.mp4")] + [
    Path(f"Budapest-{k}-English.mp4") for k in KEYS[1:]
]
REF = Path("SeineF-English.mp4")
SHA = "5dc82bc55f5123c8ae31f57ed36a9650aa49238afeab086d9922ad7778f05576"
REF_SHA = "db9b948a4ace88d32c082c51e7bd9dc3d89a855dbb9f34f945f72eb227cf68cd"
# Same clear interior windows as the 11Mix diagnosis, after the tram leaves.
BUD = [
    (182, 650, 246, 706),
    (293, 650, 359, 706),
    (409, 650, 473, 706),
    (1373, 650, 1434, 695),
    (1473, 650, 1535, 695),
    (1575, 650, 1626, 692),
    (165, 566, 247, 588),
    (1459, 566, 1529, 588),
]
PAR = [
    (124, 440, 190, 496),
    (193, 440, 259, 496),
    (303, 440, 369, 496),
    (373, 440, 439, 496),
    (451, 440, 517, 496),
]


def check():
    assert hashlib.sha256(REF.read_bytes()).hexdigest() == REF_SHA
    audit(REF)
    base = json.loads(Path("../wan-b-11/Mix/pipeline.json").read_text())
    data = {}
    for k in KEYS[1:]:
        folder = Path(k[2:])
        manifest = json.loads((folder / "Budapest.scene.json").read_text())
        pipeline = json.loads((folder / "pipeline.json").read_text())
        assert pipeline["control"] == manifest["treatment"]["base_plate"]
        for f in (
            "input_frames",
            "checked_frames",
            "ordered_once_per_input",
            "unique_motion_frames",
            "city_sigma_native",
            "lighting",
        ):
            assert base[f] == pipeline[f]
        assert pipeline["water_checks"] == 360 and pipeline["city_focus_calls"] == 0
        trace = np.loadtxt(folder / "river.csv", delimiter=",")
        assert np.array_equal(trace[:, 0], np.arange(360)) and np.isfinite(trace).all()
        for f in ("wan12_water.py", "motion_near.py", "motion_near.sh"):
            src = Path(__file__).with_name(f)
            expected = manifest["source_assets"][f]
            if (
                f == "wan12_water.py"
                and k != "12A"
                and expected
                == "0c256632dbc57ef7ca3ea409c062a6074537ec84330237d04a465bfe3a4a739e"
            ):
                # The 12A retake changed its isolated gain calculation only.
                previous = Path("proof/initial.py")

                def common(path):
                    code = path.read_text()
                    return code[: code.index('if self.key == "A":')], code[
                        code.index('if self.key == "B":') :
                    ]

                assert common(src) == common(previous)
                src = previous
            assert hashlib.sha256(src.read_bytes()).hexdigest() == expected
        data[k] = pipeline
    Path("pipeline.json").write_text(json.dumps(data, indent=2))
    return masters(
        KEYS,
        FILES,
        SHA,
        fields=("wan10", "wan11", "deck", "source_plate"),
        assets=("wan11_city.py", "wan10_city.py", "wan07_city.py"),
    )


def view(img, name, paris):
    p = np.full((1080, 640, 3), 22, np.uint8)
    label(p, name, 12, 30)
    p[42:402] = cv.resize(img, (640, 360), interpolation=cv.INTER_AREA)
    a, b, y = (40, 1314, 383) if paris else (128, 1338, 520)
    for x, j in [(a, 410), (b, 748)]:
        p[j : j + 332] = cv.resize(
            img[y : y + 228, x : x + 440], (640, 332), interpolation=cv.INTER_CUBIC
        )
    return p


def crops(img, name, paris):
    p = np.full((270, 960, 3), 22, np.uint8)
    label(p, name, 12, 30)
    a, b, y = (24, 1298, 383) if paris else (105, 1320, 520)
    p[42:, :476] = img[y : y + 228, a : a + 476]
    p[42:, 484:] = img[y : y + 228, b : b + 476]
    return p


def score(seq):
    raw = np.float32(seq)
    v = np.stack([cv.GaussianBlur(im, (0, 0), 1.25) for im in raw])
    v -= v.mean(0)

    def corr(a, b):
        return float((a * b).mean() / np.sqrt((a * a).mean() * (b * b).mean()))

    width = next((i for i in range(1, 31) if corr(v[:, :, :-i], v[:, :, i:]) < 0.5), 31)
    scores = [
        corr(v[:-8, :, 12:-12], v[8:, :, 12 + i : v.shape[2] - 12 + i])
        for i in range(-12, 13)
    ]
    steps = np.abs(np.diff(v, axis=0)).mean((1, 2))
    return {
        "length": width,
        "match": round(corr(v[:-8], v[8:]), 3),
        "rms": round(float(v.std()), 2),
        "dx8": int(np.argmax(scores) - 12),
        "max_step": round(float(steps.max()), 2),
        "median_step": round(float(np.median(steps)), 2),
        "mean": round(float(raw.mean()), 2),
    }


def main():
    cv.setNumThreads(2)
    audio = check()
    readers = [
        cv.VideoCapture(str(f), cv.CAP_FFMPEG, [cv.CAP_PROP_N_THREADS, 2])
        for f in [*FILES, REF]
    ]
    streams = {k: writer("11Mix-vs-" + k, 1920, 1080, FILES[0]) for k in KEYS[1:]}
    streams["River"] = writer("River", 1920, 1080, FILES[0])
    streams["Finalists"] = writer("Finalists", 1920, 1080, FILES[0])
    series = [[[] for _ in (PAR if i == 7 else BUD)] for i in range(8)]
    faces = []
    rail = []
    for n in range(360):
        shots = [r.read()[1] for r in readers]
        assert all(x is not None for x in shots)
        faces.append([im[140:342, 845:985].mean() for im in shots[:-1]])
        rail.append([im[608:628, 195:430].mean() for im in shots[:-1]])
        panels = []
        strip = []
        for i, (img, title) in enumerate(zip(shots, LABELS, strict=True)):
            if n >= 96:
                for arr, (x, y, r, b) in zip(
                    series[i], PAR if i == 7 else BUD, strict=True
                ):
                    arr.append(cv.cvtColor(img[y:b, x:r], cv.COLOR_BGR2GRAY))
            panels.append(view(img, title, i == 7))
            strip.append(crops(img, title, i == 7))
        for i, k in enumerate(KEYS[1:], 1):
            board = np.hstack([panels[0], panels[i], panels[7]])
            streams[k].stdin.write(board.tobytes())
            if n == 192:
                cv.imwrite(f"comparison-{k}.png", board)
        grid = np.vstack(
            [
                np.hstack([strip[i], strip[j]])
                for i, j in [(0, 7), (1, 2), (3, 4), (5, 6)]
            ]
        )
        streams["River"].stdin.write(grid.tobytes())
        focus = np.full((1080, 1920, 3), 22, np.uint8)
        for i, j in enumerate((0, 7, 5, 6)):
            row, col = divmod(i, 2)
            tile = focus[row * 540 : (row + 1) * 540, col * 960 : (col + 1) * 960]
            tile[:44] = 22
            label(tile, LABELS[j], 15, 32)
            x, y = (28, 363) if j == 7 else (110, 505)
            tile[44:] = cv.resize(
                shots[j][y : y + 248, x : x + 480],
                (960, 496),
                interpolation=cv.INTER_CUBIC,
            )
        streams["Finalists"].stdin.write(focus.tobytes())
        if n == 192:
            cv.imwrite("River.png", grid)
            cv.imwrite("Finalists.png", focus)
        if n % 60 == 0:
            print("frame", n, flush=True)
    for r in readers:
        assert not r.read()[0]
        r.release()
    for name, p in streams.items():
        p.stdin.close()
        path = name if name in ("River", "Finalists") else "11Mix-vs-" + name
        assert p.wait() == 0 and audit(path + ".mp4") == audio
    result = {}
    for i, k in enumerate([*KEYS, "Seine F"]):
        values = [score(s) for s in series[i]]
        samples = values[:6]
        stats = {
            m: round(float(np.median([s[m] for s in samples])), 3) for m in samples[0]
        }
        stats["lit_rms"] = (
            values[1]["rms"]
            if i < 7
            else float(np.median([values[j]["rms"] for j in [0, 2, 4]]))
        )
        if i < 7:
            for title, d in [("face", faces), ("rail", rail)]:
                a = np.array(d)
                stats[title + "_max_mean_change_vs_control"] = round(
                    float(abs(a[:, i] - a[:, 0]).max()), 3
                )
        if i < 7:
            assert stats["rail_max_mean_change_vs_control"] < 0.7, k
            assert stats["face_max_mean_change_vs_control"] < 0.2, k
        result[k] = {"medians": stats, "regions": values}
        print(k, stats)
    Path("Water.json").write_text(json.dumps(result, indent=2))
    Path("Review.html").write_bytes(
        Path(__file__).with_name("wan12_review.html").read_bytes()
    )


if __name__ == "__main__":
    main()
