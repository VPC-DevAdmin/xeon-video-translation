"""Run in wan-b-15. Compare the 14D lighting controls with Seine F."""

import json
from pathlib import Path

import cv2 as cv
import numpy as np

from review_buda_evening import FF, audit
from review_line2 import label, run
from review_wan06 import writer
from review_wan12 import REF_SHA
from review_wan13 import capture
from review_wan14 import sha

BASE = Path("../wan-b-14")
CONTROL = BASE / "Budapest-14D-English.mp4"
SEINE = Path("../wan-b-13/SeineF-English.mp4")
KEYS = ["14D", "15A", "15B", "15C", "15Mix", "Seine F"]
LABELS = [
    "14D    Baseline",
    "15A    Softer key",
    "15B    Diffuse fill",
    "15C    Reflected light",
    "15Mix    Combined",
    "Seine F    Benchmark",
]
FILES = [CONTROL, *[Path(f"Budapest-{k}-English.mp4") for k in KEYS[1:-1]], SEINE]
BOXES = {
    "forehead": (883, 175, 55, 27),
    "left": (832, 282, 32, 29),
    "right": (953, 282, 32, 29),
    "jaw": (967, 345, 22, 22),
    "nose": (890, 281, 25, 21),
}


def verify():
    assert (
        sha(CONTROL)
        == "e80447f420d0ff2e41ff1a2899a526cee6986839f61dd34fda5b1c7ab78ffc1a"
    )
    assert sha(SEINE) == REF_SHA
    audio = audit(CONTROL)
    audit(SEINE)
    ref = BASE / "D"
    parent = json.loads((ref / "Budapest.scene.json").read_text())
    pipeline = json.loads((ref / "pipeline.json").read_text())
    stats = {}
    for key, out in zip(KEYS[1:-1], FILES[1:-1], strict=True):
        root = Path(key[2:])
        m = json.loads((root / "Budapest.scene.json").read_text())
        for f in (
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
            assert m[f] == parent[f], f
        assert (
            m["profile"]["scale"] == 1
            and m["treatment"]["name"] == "NearTram-B-wan" + key
        )
        for f, v in parent["treatment"].items():
            if f not in ("name", "baseline"):
                assert m["treatment"][f] == v, f
        assert m["treatment"]["baseline"] == parent["treatment"]["name"]
        for f in (
            "wan14_presenter.py",
            "wan15_face.py",
            "render_wan15.sh",
            "motion_near.py",
        ):
            src = Path(__file__).with_name(f)
            if sha(src) != m["source_assets"][f]:
                src = Path("../wan-b-16/proof") / f
            assert sha(src) == m["source_assets"][f], f
        for file in ("window.csv", "axles.csv", "integration.csv", "interaction.csv"):
            assert np.allclose(
                np.loadtxt(root / file, delimiter=","),
                np.loadtxt(ref / file, delimiter=","),
                atol=1e-6,
            ), file
        pipe = json.loads((root / "pipeline.json").read_text())
        assert pipe == dict(pipeline, worker=m["treatment"]["name"])
        trace = np.loadtxt(root / "face.csv", delimiter=",")
        assert (
            trace.shape == (375, 5)
            and np.isfinite(trace).all()
            and (trace[:, 3:] == 0).all()
        )
        stats[key] = {
            "max_protected_linear_change": float(trace[:, 3:].max()),
            "min_ev": float(trace[:, 0].min()),
            "max_ev": float(trace[:, 1].max()),
        }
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
        print(key, "verified", flush=True)
    return stats, audio


def box_values(im, xshift, yshift, boxes=BOXES):
    values = []
    for x, y, w, h in boxes.values():
        x += xshift
        y += yshift
        v = im[y : y + h, x : x + w]
        b, _, r, _ = cv.mean(v)
        luma = cv.cvtColor(v, cv.COLOR_BGR2GRAY).astype("f")
        values.append(
            [luma.mean(), b / r, (luma - cv.GaussianBlur(luma, (5, 5), 1)).std()]
        )
    return values


def main():
    compare(KEYS, LABELS, FILES, BOXES, verify)


def compare(keys, labels, files, boxes, check):
    cv.setNumThreads(2)
    report, audio = check()
    caps = [capture(f) for f in files]
    # Follow head translation using the baseline brow and nose only. The
    # identical offset is used for all Budapest variants at this instant.
    probe = capture(files[0])
    probe.set(cv.CAP_PROP_POS_FRAMES, 192)
    template = cv.cvtColor(probe.read()[1][187:309, 828:987], cv.COLOR_BGR2GRAY)
    probe.release()
    writers = {
        k: writer(k, 1920, 1080, files[0])
        for k in ["Compare-" + v for v in keys[1:-1]] + ["Faces", "Before-after"]
    }
    series = []
    confidence = []
    for n in range(360):
        frames = [cap.read()[1] for cap in caps]
        assert all(f is not None for f in frames)
        gray = cv.cvtColor(frames[0][132:364, 744:1071], cv.COLOR_BGR2GRAY)
        _, quality, _, (u, v) = cv.minMaxLoc(
            cv.matchTemplate(gray, template, cv.TM_CCOEFF_NORMED)
        )
        confidence.append(quality)
        series.append(
            [
                box_values(f, u - 84 + (10 if i == 5 else 0), v - 55, boxes)
                for i, f in enumerate(frames)
            ]
        )
        panels = []
        tiles = []
        for i, (f, title) in enumerate(zip(frames, labels, strict=True)):
            center = 922 if i == 5 else 912
            col = np.full((1080, 640, 3), 18, np.uint8)
            label(col, title, 14, 31)
            col[44:404] = cv.resize(f, (640, 360), interpolation=cv.INTER_AREA)
            col[412:] = cv.resize(
                f[57:558, center - 240 : center + 240],
                (640, 668),
                interpolation=cv.INTER_CUBIC,
            )
            panels.append(col)
            tile = np.full((540, 640, 3), 18, np.uint8)
            label(tile, title, 14, 32)
            tile[44:] = f[54:550, center - 320 : center + 320]
            tiles.append(tile)
        boards = {
            "Compare-" + k: np.hstack((panels[0], panels[i], panels[-1]))
            for i, k in enumerate(keys[1:-1], 1)
        }
        boards["Faces"] = np.vstack(
            [np.hstack([tiles[i] for i in row]) for row in ((0, 4, 5), (1, 2, 3))]
        )
        pair = np.full((1080, 1920, 3), 18, np.uint8)
        for j, i in enumerate((0, 4)):
            part = pair[:, 960 * j : 960 * (j + 1)]
            label(part, labels[i], 14, 30)
            part[40:580] = cv.resize(frames[i], (960, 540), interpolation=cv.INTER_AREA)
            part[586:] = frames[i][56:550, 432:1392]
        boards["Before-after"] = pair
        for k, board in boards.items():
            writers[k].stdin.write(board.tobytes())
            if n in (36, 96, 192, 315):
                cv.imwrite(f"{k}-{n}.png", board)
        if n % 90 == 0:
            print(n, flush=True)
    for r in caps:
        r.release()
    for name, p in writers.items():
        p.stdin.close()
        assert p.wait() == 0 and audit(name + ".mp4") == audio
    samples = np.array(series)
    for i, k in enumerate(keys):
        d = report.setdefault(k, {})
        for j, name in enumerate(boxes):
            vals = samples[:, i, j]
            med = np.median(vals[78:], axis=0)
            delta = vals[:, 0] - samples[:, 0, j, 0]
            d[name] = {
                "level": round(float(med[0]), 2),
                "blue_over_red": round(float(med[1]), 3),
                "fine": round(float(med[2]), 2),
                "tram_delta": round(float(np.median(delta[:60])), 2),
                "clear_delta": round(float(np.median(delta[78:])), 2),
                "delta_step_p99": round(
                    float(np.percentile(abs(np.diff(delta)), 99)), 3
                ),
            }
        print(k, [d[name]["level"] for name in boxes], flush=True)
    report["brow_min_correlation"] = min(confidence)
    Path("Audit.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
