"""Validate the five 20 workers and mux the matched English audio without video transcodes.
Run with the local wan-b-20 review folder as the working directory.
"""

import hashlib
import json
import shutil
import subprocess as sp
import sys
from collections import deque
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont

JOBS = {"Control": "19A", "A": "20A", "B": "20B", "C": "20C", "Mix": "20Mix"}
LABELS = [
    "19A   Control",
    "20A   Window light",
    "20B   Traffic",
    "20C   Atmosphere",
    "20Mix   Combined",
]
FILES = [Path(f"Budapest-{name}-English.mp4") for name in JOBS.values()]
BASE = Path("../wan-b-19/A")
AUDIO = Path("../wan-b-18/Budapest-18Mix-English.mp4")
FF = ["ffmpeg", "-v", "error", "-nostdin", "-y"]


def read(p):
    return json.loads(p.read_text())


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def stream(p, kind):
    return sp.check_output(
        FF
        + [
            "-i",
            p,
            "-map",
            "0:" + kind + ":0",
            "-c",
            "copy",
            "-f",
            "hash",
            "-hash",
            "sha256",
            "-",
        ]
    )


def inspect(p):
    streams = json.loads(
        sp.check_output(["ffprobe", "-v", "error", "-show_streams", "-of", "json", p])
    )["streams"]
    v, a = streams
    assert (v["width"], v["height"], v["r_frame_rate"], v["nb_frames"]) == (
        1920,
        1080,
        "24/1",
        "360",
    )
    assert float(v["duration"]) == float(a["duration"]) == 15.0
    return (v["codec_name"], a["codec_name"], v["nb_frames"], v["duration"])


def prepare():
    ref = read(BASE / "Budapest.scene.json")
    sound = stream(AUDIO, "a")
    for key, out in zip(JOBS, FILES, strict=True):
        job = Path(key)
        raw = job / "Budapest.mp4"
        assert sha(raw) == (job / "worker.sha256").read_text().split()[0]
        scene = read(job / "Budapest.scene.json")
        for fld in (
            "profile",
            "plate_sha256",
            "depth_sha256",
            "start",
            "plate_start",
            "windows",
            "analysis",
            "restoration",
            "detail",
        ):
            assert scene[fld] == ref[fld], (key, fld)
        assert scene["profile"]["scale"] == 1 and scene["start"] == 437
        tr = scene["treatment"]
        assert tr["baseline"] == "NearTram-B-wan19A" and tr["wan20"]["trial"] == key
        assert tr["wan19"] == {"contrast_reduction": 0, "sigma_native": 2.35}
        assert read(job / "pipeline.json") == {
            **read(BASE / "pipeline.json"),
            "worker": "NearTram-B-wan20" + key,
        }
        for csv in ("window", "axles", "face", "integration", "interaction"):
            observed = np.loadtxt(job / f"{csv}.csv", delimiter=",")
            expected = np.loadtxt(BASE / f"{csv}.csv", delimiter=",")
            if csv == "face" and key in ("C", "Mix"):
                # A changed bank slightly alters the adaptive exposure trace.
                # Allow 0.001 stop at peak, keep protected deltas exactly zero.
                np.testing.assert_array_equal(observed[:, 3:], 0)
                np.testing.assert_allclose(observed[:, :2], expected[:, :2], atol=0.001)
                np.testing.assert_allclose(observed[:, 2], expected[:, 2], atol=1e-5)
                print(key, "max EV delta", np.abs(observed - expected).max(0))
            else:
                np.testing.assert_array_equal(observed, expected)
        sp.run(
            FF
            + [
                "-i",
                raw,
                "-i",
                AUDIO,
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-map_metadata",
                "-1",
                "-c",
                "copy",
                "-movflags",
                "+faststart",
                out,
            ],
            check=True,
        )
        assert stream(out, "v") == stream(raw, "v") and stream(out, "a") == sound
        print(key, inspect(out), flush=True)
    assert sha(Path("Mix/cars20.csv")) == sha(Path("B/cars20.csv"))
    for key, cols in [("A", [0, 1]), ("C", [0, 2, 3])]:
        np.testing.assert_array_equal(
            *[
                np.loadtxt(Path(i) / "bank20.csv", delimiter=",")[:, cols]
                for i in ("Mix", key)
            ]
        )
    shutil.copyfile(Path(__file__).with_name("wan20_review.html"), "index.html")


def compare():
    # Aligned wide + two fixed pixel crops at delivery resolution.
    title = Image.new("RGB", (1920, 52), "#10161e")
    draw = ImageDraw.Draw(title)
    font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 23)
    for i, label in enumerate((LABELS[0], LABELS[-1])):
        draw.text((20 + 960 * i, 12), label, fill="#e0ecec", font=font)
    title.save("title.png")
    filters = []
    for i in range(2):
        filters.extend(
            [
                f"[{i}:v]split=3[f{i}][a{i}][b{i}]",
                f"[f{i}]scale=960:540:flags=lanczos[w{i}]",
                f"[a{i}]crop=960:244:0:70[p{i}]",
                f"[b{i}]crop=960:244:960:282[r{i}]",
                f"[w{i}][p{i}][r{i}]vstack=3[c{i}]",
            ]
        )
    filters.extend(
        [
            "[c0][c1]hstack=2[rows]",
            "[2:v]format=yuv420p[h]",
            "[h][rows]vstack=2:shortest=1,setsar=1[cmp]",
        ]
    )
    sp.run(
        FF
        + [
            "-i",
            FILES[0],
            "-i",
            FILES[-1],
            "-framerate",
            "24",
            "-loop",
            "1",
            "-i",
            "title.png",
            "-filter_complex",
            ";".join(filters),
            "-map",
            "[cmp]",
            "-map",
            "0:a",
            "-t",
            "15",
            "-c:a",
            "copy",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "13",
            "-threads",
            "6",
            "-pix_fmt",
            "yuv420p",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-colorspace",
            "bt709",
            "-map_metadata",
            "-1",
            "-movflags",
            "+faststart",
            "19A-vs-20Mix.mp4",
        ],
        check=True,
    )
    print(inspect("19A-vs-20Mix.mp4"))


def analyze():
    cv.setNumThreads(2)
    regions = {
        "palace": (17, 116, 739, 250),
        "light": (637, 126, 656, 144),
        "hill": (295, 60, 720, 360),
        "lane": (1280, 411, 1550, 472),
        "sky": (320, 20, 530, 63),
        "face": (868, 193, 975, 338),
        "iron": (45, 650, 116, 822),
        "water": (211, 554, 486, 595),
    }
    results = {}
    for name, path in zip(JOBS.values(), FILES, strict=True):
        cap = cv.VideoCapture(str(path))
        seq = {k: [] for k in regions}
        q = deque(maxlen=12)
        changed = {k: [] for k in regions}
        match = []
        largest = []
        prev = None
        for n in range(360):
            ok, f = cap.read()
            assert ok, (path, n)
            if name == "19A" and n in (96, 192, 300):
                still = cv.imread(str(BASE / f"study-{n}.png"))
                match.append(float(cv.absdiff(still, f).mean()))
            y = cv.cvtColor(f, cv.COLOR_BGR2GRAY)
            if prev is not None:
                largest.append(cv.absdiff(y, prev).mean())
            prev = y
            if n < 78:
                continue
            t = ((2 * n + 1) * 25 // 48) / 25
            u = t / 15
            z = 1.005 + 0.006 * u * u * (3 - 2 * u)
            dx = 1.62 * np.sin(0.55 * t) + 0.32 * np.sin(1.24 * t + 0.31)
            dy = 1.23 * np.sin(0.72 * t + 0.19) + 0.22 * np.sin(1.37 * t)
            patches = {}
            for k, (x0, y0, x1, y1) in regions.items():
                yy, xx = np.ogrid[y0:y1, x0:x1]
                x, yc = xx - 959.5, yy - 539.5
                s = z / (1 + 0.0011 * ((x / 1101) ** 2 + (yc / 1101) ** 2))
                a = cv.remap(
                    y,
                    (959.5 + dx + x * s).astype("f"),
                    (539.5 + dy + yc * s).astype("f"),
                    cv.INTER_LINEAR,
                )
                patches[k] = cv.GaussianBlur(a.astype("f"), (0, 0), 2.0)
                seq[k].append(float(a.mean()))
                if len(q) == 12:
                    changed[k].append(
                        float((abs(patches[k] - q[0][k]) > 5).mean() * 100)
                    )
            q.append(patches)
        assert not cap.read()[0]
        cap.release()
        out = {
            "abs_difference_to_stills": match,
            "min_frame_delta": round(float(min(largest)), 3),
            "peak_frame": int(np.argmax(largest) + 1),
        }
        for k, v in seq.items():
            out[k] = {
                "range": np.round(np.percentile(v, [5, 95]), 2).tolist(),
                "max_step": round(float(abs(np.diff(v)).max()), 3),
                "moving_area": np.round(
                    np.percentile(changed[k], [10, 50, 90]), 2
                ).tolist(),
            }
        np.savetxt(
            name + ".csv",
            np.array(list(seq.values())).T,
            header=",".join(seq),
            delimiter=",",
        )
        # The first comparison starts at frame 78. Keep pairs wholly inside each interval.
        out["lane_by_interval"] = [
            round(float(np.median(changed["lane"][start - 78 : end - 90])), 2)
            for start, end in ((78, 168), (168, 264), (264, 360))
        ]
        results[name] = out
        print(name, out["lane"], out["hill"], out["light"], flush=True)
    Path("results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    for task in sys.argv[1:] or ("prepare", "compare", "analyze"):
        {"prepare": prepare, "compare": compare, "analyze": analyze}[task]()
