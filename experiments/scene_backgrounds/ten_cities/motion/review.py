"""Produce measured, matched comparisons with the accepted Seine F delivery."""

import hashlib
import json
import subprocess as sp
import sys
from pathlib import Path

import cv2 as cv
import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parents[1]
ROOT = EXP.parents[1]
sys.path[:0] = [str(EXP / "benchmark"), str(EXP / "london_lounge")]
from compare import probe, reference, same_clock
from integration import camera

CONTROL = json.loads((EXP / "benchmark/seine-f.json").read_text())
BASE = ROOT / CONTROL["delivery"]
REF = reference(CONTROL, BASE)
NAMES = ["SeineF", "Budapest", "Prague", "Trafalgar"]
LABEL = [
    "00    /    Seine F     •     Control",
    "01    /    Budapest     •     Chain Bridge",
    "02    /    Prague     •     Charles Bridge",
    "03    /    London     •     Trafalgar Square",
]
FF = ["ffmpeg", "-v", "error", "-y", "-nostdin"]
# Coordinates in a half-size view. Use only areas outside the gesture envelope.
ZONES = [
    [
        (155, 218, 274, 270),
        (1, 207, 148, 259),
        (560, 123, 838, 150),
        (1, 293, 205, 302),
    ],
    [(19, 299, 219, 324), (1, 249, 236, 295), (650, 207, 785, 238), (3, 333, 200, 340)],
    [
        (15, 245, 254, 281),
        (696, 214, 937, 254),
        (95, 139, 256, 165),
        (125, 300, 302, 306),
    ],
    [(5, 244, 91, 327), (147, 274, 273, 306), (139, 292, 266, 335), (1, 348, 245, 366)],
]


def packet(path):
    return hashlib.sha256(
        sp.check_output(
            FF + ["-i", str(path), "-map", "0:a", "-c:a", "copy", "-f", "adts", "-"]
        )
    ).hexdigest()


def output(i):
    return BASE if not i else Path(NAMES[i] + "-English.mp4")


def check(i):
    name = NAMES[i]
    out = output(i)
    if i:
        meta = json.loads(Path(name + ".scene.json").read_text())
        for k in ("analysis", "windows", "detail", "start", "restoration"):
            assert meta[k] == REF[k], k
        assert meta["profile"] == dict(REF["profile"], x=[0, -10, 50, 290][i])
        sp.run(
            FF
            + [
                "-i",
                name + ".mp4",
                "-i",
                str(BASE),
                "-map",
                "0:v",
                "-map",
                "1:a",
                "-c",
                "copy",
                "-movflags",
                "+faststart",
                "-metadata",
                "comment=Original English and generated scenery. Controlled visual comparison using Seine F audio.",
                str(out),
            ],
            check=True,
        )
    v = probe(out)
    assert (v["width"], v["height"], float(v["duration"]), int(v["nb_frames"])) == (
        1920,
        1080,
        15,
        360,
    )
    assert same_clock(out)
    assert packet(out) == packet(BASE)
    cap = cv.VideoCapture(str(out))
    series = []
    for n in range(360):
        good, im = cap.read()
        assert good
        if n in (0, 138, 300):
            cv.imwrite(f"{name}-{n}.png", im)
        y = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
        z, dx, dy = camera(int((n + 0.5) * 25 / 24) / 25)
        m = cv.getRotationMatrix2D((959.5, 539.5), 0, z)
        m[:, 2] += [dx, dy]
        m[:, :2] *= 2
        flat = cv.warpAffine(
            cv.GaussianBlur(y, (7, 7), 1.45),
            m,
            (960, 540),
            flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP,
        )
        series.append([flat[b:d, a:c] for a, b, c, d in ZONES[i]])
    cap.release()
    metrics = []
    for values in zip(*series, strict=True):
        a = np.float32(values)
        q = np.sqrt(np.mean(np.diff(a, axis=0) ** 2, axis=(1, 2)))
        metrics.append(
            {
                "sd": round(float(np.std(a, axis=0).mean()), 2),
                "step": round(float(np.median(q)), 2),
                "max_step": round(float(q.max()), 2),
                "peak_frame": int(q.argmax() + 1),
            }
        )
    record = {
        "clip": name,
        "probe": v,
        "matched_audio": packet(out),
        "regions": ZONES[i],
        "motion": metrics,
    }
    Path(name + ".review.json").write_text(json.dumps(record, indent=2))
    print(name, metrics, flush=True)


def grid():
    cmd = FF.copy()
    filters = []
    for i in range(4):
        cmd += ["-i", str(output(i))]
        filters.append(
            f"[{i}:v]scale=960:540:flags=lanczos,pad=960:582:0:42:color=0x0C141F,drawtext=fontfile='/System/Library/Fonts/Supplemental/Arial Bold.ttf':text='{LABEL[i]}':x=22:y=10:fontsize=21:fontcolor=0xFFE1AD[v{i}]"
        )
    filters.append(
        "[v0][v1][v2][v3]xstack=inputs=4:layout=0_0|960_0|0_582|960_582[grid]"
    )
    sp.run(
        cmd
        + [
            "-filter_complex",
            ";".join(filters),
            "-map",
            "[grid]",
            "-map",
            "0:a",
            "-c:a",
            "copy",
            "-c:v",
            "libx264",
            "-crf",
            "15",
            "-preset",
            "fast",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "Compare.mp4",
        ],
        check=True,
    )
    assert packet("Compare.mp4") == packet(BASE) and same_clock("Compare.mp4")
    sp.run(FF + ["-i", "Compare.mp4", "-frames:v", "1", "Compare.png"], check=True)


if __name__ == "__main__":
    for key in sys.argv[1:]:
        if key == "grid":
            grid()
        else:
            check(NAMES.index(key))
