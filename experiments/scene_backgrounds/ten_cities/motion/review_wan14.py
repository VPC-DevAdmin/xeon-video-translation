"""Verify unchanged sources and compare presenter integration at matched times."""

import hashlib
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from review_buda_evening import FF, audit
from review_line2 import label, run
from review_wan06 import writer
from review_wan12 import REF_SHA
from review_wan13 import capture

BASE = Path("../wan-b-13")
CONTROL = BASE / "Budapest-13Mix-English.mp4"
SEINE = BASE / "SeineF-English.mp4"
NAMES = ["13Mix", "14A", "14B", "14Mix", "14C", "14D", "Seine F"]
FILES = [CONTROL, *[Path(f"Budapest-{k}-English.mp4") for k in NAMES[1:-1]], SEINE]
BOXES = {
    "hair": (886, 119, 90, 19),
    "forehead": (883, 182, 60, 28),
    "left_cheek": (831, 289, 32, 28),
    "shadow_jaw": (979, 345, 20, 24),
    "right_shoulder": (1116, 501, 60, 40),
    "wool": (669, 568, 92, 118),
    "post": (47, 618, 70, 217),
    "sky": (303, 26, 76, 42),
    "ledge": (536, 992, 68, 37),
}


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def verify():
    assert (
        sha(CONTROL)
        == "e0d64367566947a61261500e916a91344be9c38eb5c96c901281f5bbf6e1374d"
    )
    assert sha(SEINE) == REF_SHA
    audio = audit(CONTROL)
    audit(SEINE)
    parent = json.loads((BASE / "Mix/Budapest.scene.json").read_text())
    stats = {}
    for key, out in zip(NAMES[1:-1], FILES[1:-1], strict=True):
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
        assert m["treatment"]["base_plate"] == parent["plate_sha256"]
        for f in ("wan_departure", "near_pest", "deck", "wan13", "wan05", "placement"):
            assert m["treatment"][f] == parent["treatment"][f], f
        for f in ("wan14_presenter.py", "render_wan14.sh", "motion_near.py"):
            src = Path(__file__).with_name(f)
            if (
                key == "14D"
                and f == "motion_near.py"
                and sha(src) != m["source_assets"][f]
            ):
                src = Path("../wan-b-15/proof/motion_near.py")
            if (
                key == "14D"
                and f == "wan14_presenter.py"
                and sha(src) != m["source_assets"][f]
            ):
                src = Path("../wan-b-16/proof") / f
            if key != "14D" and sha(src) != m["source_assets"][f]:
                src = Path("proof/strong" if key == "14C" else "proof/first") / f
            assert sha(src) == m["source_assets"][f], f
        for file in ("window.csv", "axles.csv"):
            assert np.allclose(
                np.loadtxt(root / file, delimiter=","),
                np.loadtxt(BASE / "Mix" / file, delimiter=","),
                atol=1e-5,
            )
        # The three feathered variants must share the same silhouette
        # throughout. Compare A against the original sharp control.
        match = BASE / "Mix" if key == "14A" else Path("B")
        assert np.allclose(
            np.loadtxt(root / "interaction.csv", delimiter=","),
            np.loadtxt(match / "interaction.csv", delimiter=","),
            rtol=1e-5,
        )
        trace = np.loadtxt(root / "integration.csv", delimiter=",")
        if key in ("14Mix", "14C", "14D"):
            assert np.allclose(
                trace[:, :2],
                np.loadtxt("B/integration.csv", delimiter=",")[:, :2],
                rtol=1e-5,
            )
        pipe = json.loads((root / "pipeline.json").read_text())
        assert pipe["checked_frames"] == 375 and pipe["unique_motion_frames"] == 360
        assert pipe["ordered_once_per_input"] == [
            "light",
            "background",
            "camera",
            "grain",
        ]
        assert trace.shape == (375, 5) and np.isfinite(trace).all()
        stats[key] = {
            "sleeve_transition_px": trace[:, :2].mean(0).round(3).tolist(),
            "pipeline": pipe,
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


def metrics(img):
    result = []
    for x, y, w, h in BOXES.values():
        a = img[y : y + h, x : x + w]
        b, _g, r = cv.mean(a)[:3]
        v = cv.cvtColor(a, cv.COLOR_BGR2GRAY).astype("f")
        result.append(
            [
                b / max(r, 1),
                v.mean(),
                np.percentile(v, 5),
                (v - cv.GaussianBlur(v, (5, 5), 1)).std(),
            ]
        )
    return np.array(result)


def panel(im, title):
    col = np.full((1080, 640, 3), 18, np.uint8)
    label(col, title, 14, 31)
    col[42:402] = cv.resize(im, (640, 360), interpolation=cv.INTER_AREA)
    col[408:840] = im[60:492, 600:1240]
    col[846:, :317] = im[493:727, 417:734]
    col[846:, 323:] = im[493:727, 1107:1424]
    return col


def main():
    cv.setNumThreads(2)
    report, audio = verify()
    cap = [capture(f) for f in FILES]
    streams = {
        k: writer(k, 1920, 1080, CONTROL)
        for k in ("Reference", "Progression", "Edges", "Lighting")
    }
    samples = []
    for n in range(360):
        shots = [r.read()[1] for r in cap]
        assert all(x is not None for x in shots)
        if n >= 78:
            samples.append([metrics(f) for f in shots[:6]])
        cols = [panel(im, title) for im, title in zip(shots, NAMES, strict=True)]
        grid = np.vstack(
            [
                np.hstack(
                    [
                        cv.resize(shots[i], (960, 540), interpolation=cv.INTER_AREA)
                        for i in row
                    ]
                )
                for row in ((0, 1), (2, 3))
            ]
        )
        for i, title in enumerate(NAMES[:4]):
            x, y = (i % 2) * 960, (i // 2) * 540
            grid[y : y + 40, x : x + 128] = 20
            label(grid, title, x + 10, y + 30)
        detail = np.full_like(grid, 18)
        for i, j in enumerate((0, 5)):
            col = detail[:, i * 960 : i * 960 + 960]
            label(col, NAMES[j], 15, 30)
            col[40:680] = cv.resize(
                shots[j][55:535, 563:1283], (960, 640), interpolation=cv.INTER_CUBIC
            )
            col[686:880, :478] = shots[j][501:695, 308:786]
            col[686:880, 482:] = shots[j][501:695, 1080:1558]
            col[886:] = shots[j][886:, 450:1410]
        for k, frame in zip(
            streams,
            [
                np.hstack([cols[0], cols[5], cols[6]]),
                grid,
                detail,
                np.hstack([cols[3], cols[5], cols[4]]),
            ],
            strict=True,
        ):
            streams[k].stdin.write(frame.tobytes())
            if n in (36, 96, 192, 336):
                cv.imwrite(f"{k}-{n}.png", frame)
        if n % 90 == 0:
            print(n, flush=True)
    for r in cap:
        r.release()
    for name, p in streams.items():
        p.stdin.close()
        assert p.wait() == 0 and audit(name + ".mp4") == audio
    samples = np.array(samples)
    for i, k in enumerate(NAMES[:6]):
        d = report.setdefault(k, {})
        d["regions"] = {}
        for j, name in enumerate(BOXES):
            data = np.median(samples[:, i, j], axis=0).round(3)
            delta = samples[:, i, j, 1] - samples[:, 0, j, 1]
            d["regions"][name] = {
                **dict(
                    zip(
                        ["blue_red", "luma", "p05", "fine_detail"],
                        data.tolist(),
                        strict=True,
                    )
                ),
                "delta_step_p99": round(
                    float(np.percentile(abs(np.diff(delta)), 99)), 3
                ),
            }
    Path("Audit.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
