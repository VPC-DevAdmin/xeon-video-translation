"""Deliver C and D from fresh worker renders in a separate source-cd folder."""

import json
import subprocess as sp
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
from review_c_seine import reference
from review_seine import FF, comparison, header, lum, packet, verify


def deliver():
    names = []
    b, c, d = [
        json.loads(Path(name + ".scene.json").read_text())
        for name in ("../SeineB", "SeineC", "SeineD")
    ]
    for key in ("analysis", "profile", "windows", "detail", "restoration", "start"):
        assert b[key] == c[key] == d[key], key
    assert d["profile"]["scale"] == 1 and d["baseline"] == "SeineC"
    for key in ("aligned.npy", "badge.npy", "quay.png", "cruise.png"):
        assert (
            b["source_assets"][key]
            == c["source_assets"][key]
            == d["source_assets"][key]
        )
    audio = "../SeineC-English.mp4"
    for version in "CD":
        source = f"Seine{version}.mp4"
        name = f"Seine{version}-English.mp4"
        sp.run(
            FF
            + [
                "-i",
                source,
                "-i",
                audio,
                "-map",
                "0:v",
                "-map",
                "1:a",
                "-c",
                "copy",
                "-movflags",
                "+faststart",
                "-metadata",
                "comment=English source with a generated Paris-inspired setting and layered motion",
                name,
            ],
            check=True,
        )
        verify(name)
        assert packet(source, "v") == packet(name, "v")
        assert packet(audio, "a") == packet(name, "a")
        names.append(name)
    return names


def review(ref):
    names = deliver()
    frames = []
    metrics = {}
    for label, name in zip(["Original", "Seine C", "Seine D"], [ref, *names]):
        png = label.replace(" ", "-") + ".png"
        sp.run(
            FF
            + [
                "-i",
                name,
                "-frames:v",
                "1",
                "-vf",
                "scale=in_color_matrix=bt709:out_range=full",
                png,
            ],
            check=True,
        )
        f = cv.imread(png)
        water = lum(f[470:524, 325:505])
        lamps = lum(f[180:278, :760])
        metrics[label] = {
            "water_median": float(np.median(water)),
            "lamp_band_above_220": int((lamps > 220).sum()),
        }
        frames.append(
            np.vstack(
                [
                    header(640, label),
                    cv.resize(f, (640, 360), interpolation=cv.INTER_AREA),
                    f[175:561, :640],
                ]
            )
        )
    cv.imwrite("Original-CD.png", np.hstack(frames))
    values = []

    def observe(i, pair):
        a, b = map(lum, pair)
        data = [np.mean(abs(a[165:403, 850:986] - b[165:403, 850:986]))]
        for f in (a, b):
            data.extend(
                [
                    f[470:524, 325:505].mean(),
                    f[186:257, 245:276].mean(),
                    f[592:606, 18:390].mean(),
                    f[274:302, 55:440].mean(),
                ]
            )
        values.append(data)

    comparison(
        names,
        "Seine-CD",
        ["Seine C   /   Source render", "Seine D   /   Revised river and lights"],
        observe,
    )
    v = np.asarray(values)
    metrics["median_face_abs_delta"] = float(np.median(v[:, 0]))
    for n, label in enumerate(["Seine C", "Seine D"]):
        region = v[:, 1 + 4 * n : 5 + 4 * n]
        metrics[label]["peak_step"] = dict(
            zip(
                ["water", "lamp", "stone", "traffic"],
                abs(np.diff(region, axis=0)).max(0).tolist(),
            )
        )
    Path("SeineD-review.json").write_text(json.dumps(metrics, indent=2))
    print(metrics, flush=True)
    reference(ref, "D")


if __name__ == "__main__":
    cv.setNumThreads(2)
    review(sys.argv[1])
