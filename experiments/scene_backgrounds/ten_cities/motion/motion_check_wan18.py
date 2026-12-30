"""Run in wan-b-18. Check the encoded trial, original English audio and both controls."""

import csv
import json
import subprocess as sp
from pathlib import Path

import cv2 as cv
import numpy as np

from motion_check_wan17 import analyze, grid, pct, project
from review_wan18 import crop_metrics, gray

root = Path("motion")
worker = root / "worker"
paths = [
    Path("../wan-b-17/Budapest-17Mix-English.mp4"),
    Path("Budapest-18Mix-English.mp4"),
    Path("../wan-b-13/SeineF-English.mp4"),
]
keys = ["17Mix", "18Mix", "SeineF"]


def read(folder, name):
    return json.loads((folder / name).read_text())


def stream(path, track):
    return (
        sp.check_output(
            [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                str(path),
                "-map",
                f"0:{track}:0",
                "-c",
                "copy",
                "-f",
                "hash",
                "-hash",
                "sha256",
                "-",
            ]
        )
        .decode()
        .strip()
    )


def validate():
    original = read(Path("Mix"), "Budapest.scene.json")
    actual = read(worker, "Budapest.scene.json")
    for k in (
        "analysis",
        "profile",
        "detail",
        "plate_sha256",
        "depth_sha256",
        "windows",
        "restoration",
        "start",
        "plate_start",
    ):
        assert actual[k] == original[k], k
    assert original["profile"]["scale"] == 1
    for k in ("wan18", "wan17", "baseline", "near_pest"):
        assert actual["treatment"][k] == original["treatment"][k], k
    assert read(worker, "pipeline.json") == dict(
        read(Path("Mix"), "pipeline.json"), worker="NearTram-B-wan18MixMotion"
    )
    for f in (
        "window.csv",
        "axles.csv",
        "face.csv",
        "integration.csv",
        "interaction.csv",
    ):
        np.testing.assert_allclose(
            np.loadtxt(worker / f, delimiter=","),
            np.loadtxt(Path("Mix") / f, delimiter=","),
            atol=1e-5,
        )
    assert stream(paths[1], "a") == stream(paths[0], "a")
    assert stream(paths[1], "v") == stream(worker / "Budapest.mp4", "v")
    print("Input, pass, tram, matte, face and stream checks passed", flush=True)


def assess():
    caps = [cv.VideoCapture(str(p)) for p in paths]
    for cap in caps:
        assert cap.get(5) == 24 and cap.get(7) == 360
    templates = [gray(cv.imread(f"native/{k}-192.png"))[195:281, 812:999] for k in keys]
    ledge = [
        grid(b)
        for b in [(562, 1002, 40, 30), (1220, 1002, 60, 30), (1460, 1002, 60, 30)]
    ]
    data = []
    raw = {}
    for n in range(360):
        row = {"frame": n, "s": n / 24}
        grays = []
        for cap, template, name in zip(caps, templates, keys, strict=True):
            ok, im = cap.read()
            assert ok and im.shape == (1080, 1920, 3)
            if n in (36, 192, 300):
                raw[f"{name}-{n}"] = round(
                    float(cv.absdiff(im, cv.imread(f"native/{name}-{n}.png")).mean()), 3
                )
            g = gray(im)
            grays.append(g)
            _, peak, _, (i, j) = cv.minMaxLoc(
                cv.matchTemplate(g[145:331, 757:1054], template, cv.TM_CCOEFF_NORMED)
            )
            shift = i - 55, j - 50
            if name == "17Mix":
                shared = shift
            elif name == "18Mix":
                shift = shared
            d = crop_metrics(im, shift)
            row.update(
                {
                    f"{name}_{k}": d[k]
                    for k in (
                        "face",
                        "bank",
                        "ratio",
                        "bankBR",
                        "foreheadBR",
                        "woolHP",
                        "foreheadHP",
                    )
                }
            )
            row[name + "_track"] = peak
        diff = grays[1].astype("f") - grays[0]
        for key, c in zip(("left", "right", "far"), ledge, strict=True):
            patch = cv.remap(diff, *project(*c, n / 24), cv.INTER_LINEAR)
            row["stone_" + key] = patch.mean()
        for label, x, y, w, h in (
            ("cheek", 860, 195, 105, 123),
            ("shirt", 690, 569, 92, 90),
            ("river", 1370, 643, 229, 57),
            ("ridge", 645, 61, 131, 49),
        ):
            v = diff[y : y + h, x : x + w]
            row[label + "_mean_change"] = v.mean()
            row[label + "_mad"] = np.abs(v).mean()
        data.append(row)
    for c in caps:
        c.release()
    with (root / "scene.csv").open("w") as file:
        w = csv.DictWriter(file, fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)
    fields = {k: np.asarray([r[k] for r in data], dtype=float) for k in data[0]}
    report = {"raw_frame_mae": raw}
    for scene, a, b in (("tram", 0, 78), ("open", 78, 360), ("gesture", 288, 322)):
        stats = {}
        for k, arr in fields.items():
            x = arr[a:b]
            diff = abs(np.diff(x))
            stats[k] = {
                "range": pct(x),
                "step": pct(diff),
                "peak_step": [
                    round(float(diff.max()), 4),
                    round(float(diff.argmax() + 1 + a) / 24, 3),
                ],
            }
        report[scene] = stats
    (root / "scene.json").write_text(json.dumps(report, indent=2))
    print(raw, flush=True)
    for k in (
        "17Mix_ratio",
        "18Mix_ratio",
        "SeineF_ratio",
        "18Mix_bank",
        "18Mix_track",
        "stone_left",
        "stone_right",
        "stone_far",
        "ridge_mean_change",
        "cheek_mean_change",
    ):
        print(k, report["open"][k], flush=True)


if __name__ == "__main__":
    validate()
    assess()
    analyze(paths=paths[:2], versions=keys[:2], check_stills=False)
