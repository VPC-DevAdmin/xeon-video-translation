"""In wan-b-17, verify English input and produce a matched, fixed-region comparison."""

import csv
import hashlib
import json
import shutil
from pathlib import Path
from statistics import median

import cv2 as cv
import numpy as np

from wan17_metrics import measure, regions, transitions

BASE = Path("../wan-b-16")
PHOTO = BASE / "photo-study"
DEST = Path("study")
FRAMES = (36, 192, 300)
VARIANTS = ("17A", "17B", "17C", "17D", "17E", "17F", "17Mix")
VERSIONS = ("16Mix", "16A", *VARIANTS, "Ref")


def read(root, name):
    return json.loads((root / name).read_text())


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def verify():
    parent = read(BASE / "A", "Budapest.scene.json")
    pipeline = read(BASE / "A", "pipeline.json")
    audit = {}
    for version in ("16Mix", *VARIANTS):
        control = version == "16Mix"
        root = BASE / "Mix" if control else Path(version[2:])
        m = read(root, "Budapest.scene.json")
        for k in (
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
            assert m[k] == parent[k], (version, k)
        name = "NearTram-B-wan" + version
        assert m["treatment"]["name"] == name and m["profile"]["scale"] == 1
        assert read(root, "pipeline.json") == dict(pipeline, worker=name)
        for k in ("window.csv", "axles.csv"):
            assert np.allclose(
                np.loadtxt(root / k, delimiter=","),
                np.loadtxt(BASE / "A" / k, delimiter=","),
                atol=1e-6,
            )
        f = np.loadtxt(root / "face.csv", delimiter=",")
        assert f.shape == (375, 5) and not f[:, 3:].any()
        if not control:
            assert m["treatment"]["baseline"] == parent["treatment"]["name"]
            for k, v in parent["source_assets"].items():
                if k not in ("motion_near.py", "trial.txt"):
                    assert m["source_assets"][k] == v, k
            for k in ("wan17_study.py", "motion_near.py", "render_wan17.sh"):
                file = Path(__file__).with_name(k)
                if k == "motion_near.py" and sha(file) != m["source_assets"][k]:
                    file = Path("../wan-b-18/proof") / k
                assert sha(file) == m["source_assets"][k], k
        audit[version] = {
            "scale": m["profile"]["scale"],
            "source": m["analysis"]["source"],
            "pipeline": read(root, "pipeline.json"),
            "protected_face15": float(f[:, 3:].max()),
            "treatment": m["treatment"].get("wan17", "control"),
        }
    (DEST / "audit.json").write_text(json.dumps(audit, indent=2))


def main():
    DEST.mkdir(exist_ok=True)
    for name in ("wan17_review.html", "wan17_findings.js"):
        src = Path(__file__).with_name(name)
        shutil.copyfile(
            src, DEST / ("index.html" if name.endswith(".html") else "findings.js")
        )
    verify()
    # Worker OpenCV and local OpenCV use different YUV conversion. Use
    # lossless H264 samples or the full video with the original local decoder.
    for v in ("16A", *VARIANTS):
        path = Path("proof") / f"{v}.mp4"
        c = cv.VideoCapture(
            str(
                path
                if path.exists()
                else (BASE / "A" if v == "16A" else Path(v[2:])) / "Budapest.mp4"
            )
        )
        assert int(c.get(cv.CAP_PROP_FRAME_COUNT)) in (3, 360)
        for n in FRAMES:
            if not path.exists():
                c.set(cv.CAP_PROP_POS_FRAMES, n)
            ok, im = c.read()
            assert ok
            if v == "16A":
                assert np.array_equal(im, cv.imread(str(PHOTO / f"{v}-{n}.png")))
            else:
                assert cv.imwrite(str(DEST / f"{v}-{n}.png"), im)
        c.release()
    samples, edges = {}, {}
    for n in FRAMES:
        samples[n], edges[n] = {}, {}
        for v in VERSIONS:
            dest = DEST / f"{v}-{n}.png"
            if v not in VARIANTS:
                shutil.copyfile(PHOTO / dest.name, dest)
            im = cv.imread(str(dest))
            if v != "Ref":
                assert im.shape == (1080, 1920, 3)
            samples[n][v] = measure(n, im)
            y = cv.cvtColor(
                cv.resize(im, (1600, 900), interpolation=cv.INTER_AREA).astype("f"),
                cv.COLOR_BGR2GRAY,
            )
            edges[n][v] = transitions(y, -1)
    rows = []
    with (PHOTO / "targets/targets.csv").open() as f:
        for base in csv.DictReader(f):
            k, metric = base["Patch"], base["Metric"]
            ns = [int(n) for n in base["Frames"].split(",")]
            vals = {
                v: round(median(samples[n][v][k][metric] for n in ns), 3)
                for v in VERSIONS
            }
            for v in ("16A", "16Mix", "Ref"):
                assert (
                    abs(vals[v] - float(base["Generated" if v == "Ref" else v])) < 0.002
                ), (v, k)
            rows.append(
                dict(
                    group=base["Group"],
                    patch=k,
                    metric=metric,
                    frames=base["Frames"],
                    low=float(base["Proposed min"]),
                    high=float(base["Proposed max"]),
                    **vals,
                    note=base["Notes"],
                )
            )
    assert len(rows) == 160
    with (DEST / "targets.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with (DEST / "measurements.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "frame",
                "version",
                "region",
                "x",
                "y",
                "width",
                "height",
                *samples[36]["Ref"]["Sky"],
            ]
        )
        for n in FRAMES:
            for v, stats in samples[n].items():
                for k, values in stats.items():
                    w.writerow([n, v, k, *regions(n)[k], *values.values()])
    result = {
        "rows": rows,
        "edges": edges,
        "regions": {n: regions(n) for n in FRAMES},
        "samples": samples,
    }
    (DEST / "data.js").write_text("const study=" + json.dumps(result, allow_nan=False))
    (DEST / "edges.json").write_text(json.dumps(edges, indent=2))
    for v in VERSIONS:
        print(
            v,
            sum(r["low"] <= r[v] <= r["high"] for r in rows),
            [edges[n][v].get("px") for n in FRAMES],
        )


if __name__ == "__main__":
    main()
