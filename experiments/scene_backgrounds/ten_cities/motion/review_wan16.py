"""Run from wan-b-16 with existing 15Mix and Seine F controls."""

import json
import shutil
from pathlib import Path

import cv2 as cv
import numpy as np

from review_buda_evening import FF, audit
from review_line2 import run
from review_wan12 import REF_SHA
from review_wan14 import sha
from review_wan15 import BOXES, SEINE, compare

BASE = Path("../wan-b-15")
CONTROL = BASE / "Budapest-15Mix-English.mp4"
KEYS = ("15Mix", "16A", "16B", "16C", "16Mix", "Seine F")
LABELS = (
    "15Mix    Baseline",
    "16A    Hillside",
    "16B    Sky on hair and wool",
    "16C    Edge wrap",
    "16Mix    Combined",
    "Seine F    Benchmark",
)
FILES = [CONTROL, *[Path(f"Budapest-{k}-English.mp4") for k in KEYS[1:-1]], SEINE]
REGIONS = {
    **BOXES,
    "left_bank": (640, 155, 125, 120),
    "right_bank": (1058, 155, 125, 120),
    "crown": (860, 119, 90, 18),
    "left_knit": (635, 492, 52, 52),
    "right_knit": (1160, 492, 44, 56),
}


def verify():
    assert (
        sha(CONTROL)
        == "1f708ed5250637237a2d3ab1c1eb8d8f670e58b22c7fc1dc0ccfbb736cb31ded"
    )
    assert sha(SEINE) == REF_SHA
    audio = audit(CONTROL)
    audit(SEINE)
    parent = BASE / "Mix"
    reference = json.loads((parent / "Budapest.scene.json").read_text())
    pipeline = json.loads((parent / "pipeline.json").read_text())
    report = {}
    for name, out in zip(KEYS[1:-1], FILES[1:-1], strict=True):
        root = Path(name[2:])
        m = json.loads((root / "Budapest.scene.json").read_text())
        for key in (
            "analysis",
            "profile",
            "plate_sha256",
            "depth_sha256",
            "start",
            "plate_start",
            "detail",
            "restoration",
            "windows",
        ):
            assert m[key] == reference[key], key
        t = m["treatment"]
        assert t["name"] == "NearTram-B-wan" + name and m["profile"]["scale"] == 1
        assert t["baseline"] == reference["treatment"]["name"]
        for k, v in reference["treatment"].items():
            if k not in ("baseline", "name"):
                assert t[k] == v, k
        for f in (
            "wan14_presenter.py",
            "wan15_face.py",
            "wan16_scene.py",
            "motion_near.py",
            "render_wan16.sh",
        ):
            src = Path(__file__).with_name(f)
            if f == "motion_near.py" and sha(src) != m["source_assets"][f]:
                src = Path("../wan-b-17/proof") / f
            assert sha(src) == m["source_assets"][f], f
        for f in ("window.csv", "axles.csv", "integration.csv", "interaction.csv"):
            assert np.allclose(
                np.loadtxt(root / f, delimiter=","),
                np.loadtxt(parent / f, delimiter=","),
                atol=1e-6,
            ), f
        assert json.loads((root / "pipeline.json").read_text()) == dict(
            pipeline, worker=t["name"]
        )
        trace = np.loadtxt(root / "face.csv", delimiter=",")
        assert (
            trace.shape == (375, 5)
            and np.isfinite(trace).all()
            and (trace[:, 3:] == 0).all()
        )
        report[name] = {"max_protected_linear_change": float(trace[:, 3:].max())}
        run(
            *FF,
            "-i",
            root / "Budapest.mp4",
            "-i",
            CONTROL,
            "-map",
            "0:v",
            "-map",
            "1:a",
            "-c",
            "copy",
            "-map_metadata",
            "-1",
            "-movflags",
            "+faststart",
            out,
        )
        assert audit(out) == audio
        print(name, "verified", flush=True)
    return report, audio


def wipe():
    Path("stills").mkdir(exist_ok=True)
    for name, src in zip(KEYS[:-1], FILES[:-1], strict=True):
        video = cv.VideoCapture(str(src))
        try:
            for n in (36, 96, 192, 315):
                video.set(cv.CAP_PROP_POS_FRAMES, n)
                ok, frame = video.read()
                assert ok and frame.shape == (1080, 1920, 3)
                if not cv.imwrite(
                    f"stills/{name}-{n}.png", frame, [cv.IMWRITE_PNG_COMPRESSION, 1]
                ):
                    raise OSError(name)
        finally:
            video.release()
    shutil.copyfile(Path(__file__).with_name("wan16_review.html"), "index.html")


if __name__ == "__main__":
    compare(KEYS, LABELS, FILES, REGIONS, verify)
    wipe()
