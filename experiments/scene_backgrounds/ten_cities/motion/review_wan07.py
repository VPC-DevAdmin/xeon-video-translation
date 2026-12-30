"""Run in wan-b-07 with the comparison still at reference.png."""

import hashlib
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from review_buda_evening import FF, audit
from review_line2 import label, run
from review_wan06 import metrics, writer
from wan05_checks import registration

BASE = Path("../wan-b-06")
REF = BASE / "Budapest-06Mix-English.mp4"
KEYS = ["06Mix", "07A", "07B", "07C", "07D", "07Mix"]
TITLES = [
    "06Mix    Baseline",
    "07A    Bridge focus",
    "07B    Reduced glow",
    "07C    Hillside depth",
    "07D    River and fence",
    "07Mix    Combined",
]
FILES = [REF] + [Path(f"Budapest-{k}-English.mp4") for k in KEYS[1:]]


def masters(
    keys=KEYS,
    files=FILES,
    expected="5f2ae3a83fa230c5eea1fa8faf957d6a07f40e29d77f75a27146ea62b2ffc11c",
    fields=("wan06",),
    assets=(),
    workers=None,
    baseline_folder="Mix",
):
    control = files[0]
    root = control.parent
    assert hashlib.sha256(control.read_bytes()).hexdigest() == expected
    base = json.loads((root / baseline_folder / "Budapest.scene.json").read_text())
    audio = audit(control)
    for key, out in zip(keys[1:], files[1:], strict=True):
        job = (workers or {}).get(key, key)
        folder = Path(job[2:])
        m = json.loads((folder / "Budapest.scene.json").read_text())
        spec = m["treatment"]
        assert spec["name"] == "NearTram-B-wan" + job and m["profile"]["scale"] == 1
        assert (
            spec["baseline"] == base["treatment"]["name"]
            and spec["base_plate"] == base["plate_sha256"]
        )
        for field in ("profile", "analysis", "start", "plate_start", "depth_sha256"):
            assert m[field] == base[field], field
        for field in (
            "wan_departure",
            "near_pest",
            "presenter_plate",
            "ferry_enabled",
            "steady_practicals",
            "wan05",
            *fields,
        ):
            assert spec[field] == base["treatment"][field], field
        for f in (
            "passC-a.mp4",
            "exitD-a.mp4",
            "line2.json",
            "line2_mechanics.py",
            "wan05_tram.py",
            "wan06_city.py",
            "C03b.png",
            *assets,
        ):
            assert m["source_assets"][f] == base["source_assets"][f], f
        for f in ("window.csv", "axles.csv", "interaction.csv"):
            assert np.allclose(
                np.loadtxt(root / baseline_folder / f, delimiter=","),
                np.loadtxt(folder / f, delimiter=","),
                atol=1e-5,
            ), f
        run(
            *FF,
            "-i",
            folder / "Budapest.mp4",
            "-i",
            control,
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
    return audio


def panel(image, title, still=False):
    # Top is the whole shot, two details use the same display width as the still.
    im = image if still else cv.resize(image, (1664, 936), interpolation=cv.INTER_AREA)
    a = np.full((1080, 640, 3), 22, np.uint8)
    label(a, title, 14, 30)
    a[44:404] = cv.resize(image, (640, 360), interpolation=cv.INTER_AREA)
    a[410:792] = im[54:436, 1023:1663]
    a[798:938] = im[82:222, 35:675]
    a[944:] = im[488:624, :640]
    return a


def edge_checks(img, still=False):
    # Local 10-90% luma widths. Corresponding edges differ in position.
    im = img if still else cv.resize(img, (1664, 936), interpolation=cv.INTER_AREA)
    gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY).astype("f")

    def edge(a, rows, start, end, sign=1):
        samples = []
        for pos in rows:
            p = sign * a[pos - 2 : pos + 3, start:end].mean(0)
            low, high = np.median(p[:4]), np.median(p[-4:])
            if high - low < 25:
                continue
            q = np.maximum.accumulate((p - low) / (high - low))
            left, right = np.interp([0.1, 0.9], q, np.arange(len(p)))
            samples.append(right - left)
        return round(float(np.median(samples)), 2)

    return {
        "tower": edge(
            gray, range(197, 229), *((1406, 1429) if still else (1395, 1419))
        ),
        "ridge": edge(
            gray.T, range(1250, 1350), *((39, 57) if still else (41, 59)), -1
        ),
        "rail": edge(gray.T, range(269, 307), *((552, 565) if still else (545, 563))),
        "fence": edge(
            gray, range(569, 597), *((216, 233) if still else (219, 236)), -1
        ),
    }


def review():
    cv.setNumThreads(2)
    audio = masters()
    still = cv.imread("reference.png")
    assert still.shape[:2] == (946, 1663)
    reference = panel(still, "Reference     Still", True)
    edges = {"reference": edge_checks(still, True)}
    caps = [
        cv.VideoCapture(str(f), cv.CAP_FFMPEG, [cv.CAP_PROP_N_THREADS, 2])
        for f in FILES
    ]
    writers = {f"06Mix-vs-{k}": writer(f"06Mix-vs-{k}", 1920, 1080) for k in KEYS[1:]}
    writers["Bridge"] = writer("Bridge", 1920, 1080)
    trace, tracked, light_steps = [], [], []
    for n in range(360):
        imgs = [c.read()[1] for c in caps]
        assert all(i is not None for i in imgs)
        trace.append(metrics(imgs))
        if n >= 84:
            g = [cv.cvtColor(a[:800], cv.COLOR_BGR2GRAY) for a in imgs]
            if n == 84:
                ref = g
            tracked.append(
                [
                    [
                        registration(a, b, *box)
                        for box in [
                            (96, 53, 465, 194),
                            (1550, 143, 292, 211),
                            (1374, 259, 243, 125),
                            (186, 639, 308, 100),
                        ]
                    ]
                    for a, b in zip(g, ref, strict=True)
                ]
            )
            # Broad lamp cores on the crown and near cable. Check exposure
            # continuity after subpixel compensation for the shared camera.
            samples = []
            for frame, (dx, dy, _) in zip(
                g, np.asarray(tracked[-1])[:, 1, :], strict=True
            ):
                crown = cv.getRectSubPix(frame, (165, 24), (1773 + dx, 152 + dy))
                chain = cv.getRectSubPix(frame, (102, 78), (1784 + dx, 276 + dy))
                samples.append(
                    [crown.mean(), np.partition(chain.ravel(), -160)[-160:].mean()]
                )
            light_steps.append(samples)
        panels = [panel(im, title) for im, title in zip(imgs, TITLES, strict=True)]
        for i, key in enumerate(KEYS[1:], 1):
            triple = np.hstack([reference, panels[0], panels[i]])
            writers["06Mix-vs-" + key].stdin.write(triple.tobytes())
            if n == 192 or (i == 5 and n in (20, 84, 332)):
                cv.imwrite(f"comparison-{key}-{n}.png", triple)
        crops = [
            np.vstack(
                [
                    p[:44],
                    cv.resize(im, (1664, 936), interpolation=cv.INTER_AREA)[
                        52:548, 1023:1663
                    ],
                ]
            )
            for p, im in zip(panels, imgs, strict=True)
        ]
        mosaic = np.vstack([np.hstack(crops[:3]), np.hstack(crops[3:])])
        writers["Bridge"].stdin.write(mosaic.tobytes())
        if n == 192:
            cv.imwrite("Bridge.png", mosaic)
            for key, im in zip(KEYS, imgs, strict=True):
                edges[key] = edge_checks(im)
                cv.imwrite(key + "-8s.png", im)
        if n % 60 == 0:
            print("frame", n, flush=True)
    assert not any(c.read()[0] for c in caps)
    for name, proc in writers.items():
        proc.stdin.close()
        assert proc.wait() == 0
        # The reused writer takes the same previously approved English track.
        assert audit(name + ".mp4") == audio
    stats = {}
    for i, k in enumerate(KEYS):
        pts = np.asarray(tracked)[:, i]
        step = np.linalg.norm(np.diff(pts[:, :, :2], axis=0), axis=2)
        values = np.asarray(trace)[:, i]
        np.savetxt(
            k + ".csv",
            values,
            delimiter=",",
            fmt="%.4f",
            header="bright pair,wall,tree,facade detail,head L,head R,face",
        )
        stats[k] = {
            "means": values[84:].mean(0).round(2).tolist(),
            "max_face_mean_delta": round(
                float(abs(values[:, 6] - np.asarray(trace)[:, 0, 6]).max()), 3
            ),
            "max_light_step": np.abs(np.diff(np.array(light_steps)[:, i], axis=0))
            .max(0)
            .round(3)
            .tolist(),
            "max_step_px": step.max(0).round(3).tolist(),
            "min_match": pts[:, :, 2].min(0).round(4).tolist(),
        }
    Path("stability.json").write_text(
        json.dumps({"edges": edges, "stats": stats}, indent=2)
    )
    print(edges, flush=True)


if __name__ == "__main__":
    review()
