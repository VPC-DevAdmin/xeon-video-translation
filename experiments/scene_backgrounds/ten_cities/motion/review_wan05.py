"""From near-tram/wan-b-05, export and audit source-locked Budapest variants."""

import hashlib
import json
import subprocess as sp
from pathlib import Path

import cv2 as cv
import numpy as np

from review_buda_evening import BASE, FF, REF, audit
from review_line2 import label, run

TESTS = ["03", *"ABCDEFG", "Mix"]
NAMES = [
    "Wan 03   Original",
    "05A   Tram sound",
    "05B   Ironwork",
    "05C   Stone and track",
    "05D   Glass",
    "05E   Steady lighting",
    "05F   Depth",
    "05G   Quay traffic",
    "05Mix   Combined",
]
FILES = [REF] + [Path(f"Budapest-05{k}-English.mp4") for k in TESTS[1:]]


def check():
    assert (
        hashlib.sha256(REF.read_bytes()).hexdigest()
        == "781f56dc34cd96123c0e5e83872bae68177ed03fd312d5122c43b4773f819b77"
    )
    original = audit(REF)
    sound = audit(FILES[1])
    assert original != sound

    def picture(path):
        return run(*FF, "-i", path, "-map", "0:v", "-c", "copy", "-f", "hash", "-")

    assert picture(REF) == picture(FILES[1])
    manifest = json.loads((BASE / "Budapest.scene.json").read_text())
    for k, dest in zip(TESTS[2:], FILES[2:], strict=True):
        src = Path(k)
        data = json.loads((src / "Budapest.scene.json").read_text())
        assert data["treatment"]["name"] == "NearTram-B-wan05" + k
        assert data["profile"]["scale"] == 1
        for field in ("profile", "analysis", "start", "plate_start", "depth_sha256"):
            assert manifest[field] == data[field], field
        for field in ("wan_departure", "near_pest", "presenter_plate", "ferry_enabled"):
            assert data["treatment"][field] == manifest["treatment"][field], field
        for file in ("passC-a.mp4", "exitD-a.mp4", "line2.json", "line2_mechanics.py"):
            assert data["source_assets"][file] == manifest["source_assets"][file], file
        for file in ("window.csv", "interaction.csv", "axles.csv"):
            assert np.allclose(
                np.loadtxt(BASE / file, delimiter=","),
                np.loadtxt(src / file, delimiter=","),
                atol=1e-5,
            ), file
        run(
            *FF,
            "-i",
            src / "Budapest.mp4",
            "-i",
            "pass.m4a" if k == "Mix" else REF,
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
            dest,
        )
        assert audit(dest) == (sound if k == "Mix" else original)
        print("validated", k, flush=True)


def writer(name, width, height):
    return sp.Popen(
        [
            *FF,
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{width}x{height}",
            "-r",
            "24",
            "-i",
            "-",
            "-i",
            "pass.m4a",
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
            "4",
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


def crop(a, x, y, w, h):
    return a[y : y + h, x : x + w]


def signed_delta(a, b):
    return cv.GaussianBlur(cv.subtract(a, b, dtype=cv.CV_32F), (0, 0), 2)


def measure(a):
    g = cv.cvtColor(a, cv.COLOR_BGR2GRAY)
    win = g[104:164, 610:670].ravel()
    return [
        np.partition(win, -200)[-200:].mean(),
        g[152:278, 724:775].mean(),
        g[230:285, 1055:1100].mean(),
        g[169:278, 335:509].mean(),
        g[64:111, 1170:1300].mean(),
        g[296:366, 118:422].mean(),
        g[123:340, 850:995].mean(),
        g[620:631, 201:430].mean(),
        g[974:997, 202:465].mean(),
        g[930:949, 209:420].mean(),
    ]


def compare():
    cv.setNumThreads(2)
    caps = [
        cv.VideoCapture(str(f), cv.CAP_FFMPEG, [cv.CAP_PROP_N_THREADS, 2])
        for f in FILES
    ]
    board = writer("All-variants", 1920, 1080)
    ab = writer("Wan03-vs-05Mix", 1920, 588)
    detail = writer("Details", 1920, 1080)
    series = []
    for n in range(360):
        imgs = [cap.read()[1] for cap in caps]
        assert all(a is not None for a in imgs)
        series.append([measure(a) for a in imgs])
        grid = np.zeros((1080, 1920, 3), "uint8")
        for i, a in enumerate(imgs):
            x, y = i % 3 * 640, i // 3 * 360
            grid[y : y + 360, x : x + 640] = cv.resize(
                a, (640, 360), interpolation=cv.INTER_AREA
            )
            cv.rectangle(grid, (x, y + 325), (x + 316, y + 359), (21, 20, 18), -1)
            label(grid, NAMES[i], x + 12, y + 350)
        board.stdin.write(grid.tobytes())
        panel = np.zeros((588, 1920, 3), "uint8")
        for j, i in enumerate([0, 8]):
            x = j * 960
            label(panel, NAMES[i], x + 22, 32)
            panel[48:, x : x + 960] = cv.resize(
                imgs[i], (960, 540), interpolation=cv.INTER_AREA
            )
        ab.stdin.write(panel.tobytes())
        # Native pixel crops. First compare the tram and its immediate receivers,
        # then hold the same unobstructed city crop on each row.
        close = np.full_like(grid, 23)
        if n < 84:
            for i, (idx, x, y, area) in enumerate(
                [
                    (2, 0, 300, "Ironwork"),
                    (3, 0, 765, "Track and ledge"),
                    (4, 0, 297, "Glass"),
                ]
            ):
                top = i * 360
                for j, k in enumerate([0, idx]):
                    label(
                        close, "Wan 03" if j == 0 else NAMES[k], j * 960 + 15, top + 28
                    )
                    close[top + 40 : top + 355, j * 960 : j * 960 + 960] = crop(
                        imgs[k], x, y if idx != 2 else 452, 960, 315
                    )
        else:
            for j, k in enumerate([0, 5, 6, 7]):
                x, y = 960 * (j % 2), 540 * (j // 2)
                label(close, NAMES[k], x + 18, y + 28)
                close[y + 36 : y + 540, x : x + 960] = crop(imgs[k], 0, 32, 960, 504)
        detail.stdin.write(close.tobytes())
        if n in [12, 42, 72, 177, 241, 345]:
            cv.imwrite(f"compare-{n}.png", panel)
            cv.imwrite(f"detail-{n}.png", close)
        if n % 60 == 0:
            print("frame", n, flush=True)
    assert not any(cap.read()[0] for cap in caps)
    for p in (board, ab, detail):
        p.stdin.close()
        assert p.wait() == 0
    stats = {}
    for key, v in zip(TESTS, np.array(series).transpose(1, 0, 2), strict=True):
        np.savetxt(
            key + ".csv",
            v,
            delimiter=",",
            fmt="%.3f",
            header="hot pair,head L,head R,castle,ridge,trees,face,iron,stone,track",
        )
        late = v[84:]
        stats[key] = {
            "pair_range": np.ptp(late[:, 0]),
            "pair_max_step": abs(np.diff(late[:, 0])).max(),
            "means_after": late.mean(0).round(2).tolist(),
            "means_first_second": v[:24].mean(0).round(2).tolist(),
            "face_mean_max_difference": abs(v[:, 6] - np.array(series)[:, 0, 6]).max(),
        }
    Path("summary.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    check()
    compare()
