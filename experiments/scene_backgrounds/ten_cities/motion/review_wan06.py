"""Run from wan-b-06. Frame-locked masters, two-ups and native architecture strips."""

import hashlib
import json
import subprocess as sp
from pathlib import Path

import cv2 as cv
import numpy as np

from review_buda_evening import FF, audit
from review_line2 import label, run
from wan05_checks import registration

BASE = Path("../wan-b-05")
REF = BASE / "Budapest-05Mix-English.mp4"
TESTS = ["05Mix", "06A", "06B", "06C", "06Mix"]
NAMES = [
    "05Mix     Baseline",
    "06A     Trees and stone",
    "06B     Facade focus",
    "06C     Window exposure",
    "06Mix     Combined",
]
FILES = [REF] + [Path(f"Budapest-{k}-English.mp4") for k in TESTS[1:]]


def master():
    assert (
        hashlib.sha256(REF.read_bytes()).hexdigest()
        == "57426f1d6338115e708e3147e08e322a904aab533ff0475f83fd0b8512572063"
    )
    manifest = json.loads((BASE / "Mix/Budapest.scene.json").read_text())
    original = audit(REF)
    for key, path in zip(TESTS[1:], FILES[1:], strict=True):
        folder = Path(key[2:])
        data = json.loads((folder / "Budapest.scene.json").read_text())
        assert data["treatment"]["name"] == "NearTram-B-wan" + key
        assert data["profile"]["scale"] == 1
        assert data["treatment"]["base_plate"] == manifest["plate_sha256"]
        for field in ("profile", "analysis", "start", "plate_start", "depth_sha256"):
            assert manifest[field] == data[field], field
        for field in (
            "wan_departure",
            "near_pest",
            "presenter_plate",
            "ferry_enabled",
            "steady_practicals",
            "wan05",
        ):
            assert data["treatment"][field] == manifest["treatment"][field], field
        for file in (
            "passC-a.mp4",
            "exitD-a.mp4",
            "line2.json",
            "line2_mechanics.py",
            "wan05_tram.py",
            "C03b.png",
        ):
            assert data["source_assets"][file] == manifest["source_assets"][file], file
        for file in ("window.csv", "interaction.csv", "axles.csv"):
            assert np.allclose(
                np.loadtxt(BASE / "Mix" / file, delimiter=","),
                np.loadtxt(folder / file, delimiter=","),
                atol=1e-5,
            ), file
        run(
            *FF,
            "-i",
            folder / "Budapest.mp4",
            "-i",
            REF,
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
            path,
        )
        assert audit(path) == original
        print("verified", key, flush=True)


def writer(name, w, h, soundtrack=REF):
    return sp.Popen(
        [
            *FF,
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{w}x{h}",
            "-r",
            "24",
            "-i",
            "-",
            "-i",
            str(soundtrack),
            "-map",
            "0:v",
            "-map",
            "1:a",
            "-c:a",
            "copy",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-threads",
            "3",
            "-crf",
            "14",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            name + ".mp4",
        ],
        stdin=sp.PIPE,
    )


def strip(imgs):
    # Same native 768x384 crop for every variant. Repeat 05Mix beside 06Mix.
    panel = np.full((1272, 1536, 3), 23, "uint8")
    for i, k in enumerate([0, 1, 2, 3, 0, 4]):
        x, y = 768 * (i % 2), 424 * (i // 2)
        label(panel, NAMES[k], x + 12, y + 29)
        panel[y + 40 : y + 424, x : x + 768] = imgs[k][51:435, :768]
    return panel


def metrics(imgs):
    results = []
    for f in imgs:
        g = cv.cvtColor(f, cv.COLOR_BGR2GRAY)
        w = g[104:164, 610:670].ravel()
        # Sample broad interiors, away from material boundaries, over camera travel.
        wall = g[291:308, 202:263]
        leaves = g[316:352, 116:147]
        facade = g[134:174, 377:551].astype("f")
        detail = cv.GaussianBlur(facade, (0, 0), 1.15) - cv.GaussianBlur(
            facade, (0, 0), 4.5
        )
        results.append(
            [
                np.partition(w, -200)[-200:].mean(),
                wall.mean(),
                leaves.mean(),
                detail.std(),
                g[151:274, 728:774].mean(),
                g[226:272, 1050:1100].mean(),
                g[139:344, 845:985].mean(),
            ]
        )
    return results


def review():
    cv.setNumThreads(2)
    caps = [
        cv.VideoCapture(str(f), cv.CAP_FFMPEG, [cv.CAP_PROP_N_THREADS, 2])
        for f in FILES
    ]
    writers = [writer("05Mix-vs-" + k, 1920, 588) for k in TESTS[1:]]
    close = writer("Architecture", 1536, 1272)
    pairs = []
    for title in NAMES[1:]:
        board = np.full((588, 1920, 3), 23, "uint8")
        label(board, NAMES[0], 15, 32)
        label(board, title, 975, 32)
        pairs.append(board)
    trace = []
    tracked = []
    for n in range(360):
        imgs = [cap.read()[1] for cap in caps]
        assert all(a is not None for a in imgs)
        trace.append(metrics(imgs))
        if n >= 84:
            g = [cv.cvtColor(a[:500], cv.COLOR_BGR2GRAY) for a in imgs]
            if n == 84:
                ref = g
            tracked.append(
                [
                    [
                        registration(a, b, *box)
                        for box in [
                            (96, 53, 465, 194),
                            (573, 82, 154, 132),
                            (1550, 143, 292, 211),
                        ]
                    ]
                    for a, b in zip(g, ref, strict=True)
                ]
            )
        small = [cv.resize(a, (960, 540), interpolation=cv.INTER_AREA) for a in imgs]
        for i, (panel, out) in enumerate(zip(pairs, writers, strict=True)):
            panel[48:, :960] = small[0]
            panel[48:, 960:] = small[i + 1]
            out.stdin.write(panel.tobytes())
        detail = strip(imgs)
        close.stdin.write(detail.tobytes())
        if n in (20, 84, 192, 332):
            cv.imwrite(f"architecture-{n}.png", detail)
            cv.imwrite(f"pair-{n}.png", pairs[-1])
            cv.imwrite(
                f"stack-{n}.png", np.vstack([detail[-424:, :768], detail[-424:, 768:]])
            )
    assert not any(c.read()[0] for c in caps)
    for p in [*writers, close]:
        p.stdin.close()
        assert p.wait() == 0
    stats = {}
    for i, k in enumerate(TESTS):
        points = np.array(tracked)[:, i]
        step = np.linalg.norm(np.diff(points[:, :, :2], axis=0), axis=2)
        values = np.array(trace)[:, i]
        np.savetxt(
            k + ".csv",
            values,
            delimiter=",",
            fmt="%.4f",
            header="bright pair,wall,tree,facade detail,head L,head R,face",
        )
        late = values[84:]
        stats[k] = {
            "means": late.mean(0).round(2).tolist(),
            "window_range": float(np.ptp(late[:, 0])),
            "max_face_mean_delta": round(
                float(abs(values[:, 6] - np.array(trace)[:, 0, 6]).max()), 3
            ),
            "max_step_px": step.max(0).round(3).tolist(),
            "min_match": points[:, :, 2].min(0).round(4).tolist(),
        }
    print(stats)
    Path("stability.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    master()
    review()
