"""Keep the same timebase, London framing and audio for both review copies."""

import csv
import json
import subprocess as sp
from pathlib import Path

import cv2 as cv
import numpy as np

ROOT = Path("v18")
CONTROL = Path("v17/V17Mix-English.mp4")
RENDER = ROOT / "V18AB.mp4"
OUTPUT = ROOT / "V18AB-English.mp4"
AUDIO = "v17/outdoor.wav"
FF = ["ffmpeg", "-nostdin", "-y", "-v", "error"]
CODEC = [
    "-c:v",
    "libx264",
    "-preset",
    "fast",
    "-crf",
    "13",
    "-pix_fmt",
    "yuv420p",
    "-colorspace",
    "bt709",
    "-color_primaries",
    "bt709",
    "-color_trc",
    "bt709",
]
SOUND = ["-c:a", "aac", "-b:a", "256k", "-movflags", "+faststart"]


def publish():
    a, b = [
        json.loads(p.read_text())
        for p in (Path("v17/V17Mix.scene.json"), ROOT / "V18AB.scene.json")
    ]
    for field in [
        "profile",
        "analysis",
        "start",
        "detail",
        "depth_sha256",
        "plate_start",
    ]:
        assert a[field] == b[field], field
    assert b["profile"]["scale"] == 0.85 and b["windows"] == [
        {"start": 437, "end": 812, "edit_sha256": []}
    ]
    assert a["plate_sha256"] != b["plate_sha256"]
    for src, target in [(RENDER, OUTPUT), (CONTROL, ROOT / "control.mp4")]:
        sp.run(
            FF
            + [
                "-i",
                src,
                "-i",
                AUDIO,
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-t",
                "15",
                "-vf",
                "fps=24",
                *CODEC,
                *SOUND,
                "-metadata",
                "comment=Original English performance with AI-generated London scene",
                target,
            ],
            check=True,
        )


def verify(path):
    streams = json.loads(
        sp.check_output(
            ["ffprobe", "-v", "error", "-show_streams", "-of", "json", path]
        )
    )["streams"]
    v, s = streams
    assert (v["width"], v["height"], v["avg_frame_rate"], int(v["nb_frames"])) == (
        1920,
        1080,
        "24/1",
        360,
    )
    assert all(abs(float(st["duration"]) - 15) < 0.023 for st in streams)
    assert s["channels"] == 2
    return {
        k: v[k] for k in ("width", "height", "avg_frame_rate", "nb_frames", "duration")
    }


def tracks():
    old, new = {}, {}
    for j in range(4):
        for n, _, _, l, t, r, b, _ in np.loadtxt(f"v7b/bird{j}.csv", delimiter=","):
            if int(n) % 25 != 12:
                old[(int(n // 25) * 24 + int(n % 25) - (n % 25 > 12), j)] = (l, t, r, b)
    with (ROOT / "tracks.csv").open() as f:
        for row in csv.DictReader(f):
            new[int(row["tick"]), int(row["bird"])] = tuple(
                int(row[k]) for k in ("left", "top", "right", "bottom")
            )
    return old, new


def detail(frame, box, w=182, h=148):
    l, t, r, b = box
    x, y = (
        int(np.clip((l + r) * 0.5, w // 2, 1920 - w // 2)),
        int(np.clip((t + b) * 0.5, h // 2, 1080 - h // 2)),
    )
    return frame[y - h // 2 : y + h // 2, x - w // 2 : x + w // 2]


def title(width, text):
    out = np.full((38, width, 3), 25, np.uint8)
    cv.putText(out, text, (11, 26), 0, 0.62, (234, 238, 245), 1, cv.LINE_AA)
    return out


def compare():
    a, b = tracks()
    names = ["V17Mix", "V18 A+B"]
    caps = [cv.VideoCapture(str(p)) for p in (ROOT / "control.mp4", OUTPUT)]
    sheet = []
    writer = sp.Popen(
        FF
        + [
            "-f",
            "rawvideo",
            "-pixel_format",
            "bgr24",
            "-s",
            "1456x668",
            "-r",
            "24",
            "-i",
            "-",
            "-vf",
            "setpts=2*PTS,fps=24,scale=out_color_matrix=bt709",
            *CODEC,
            "-movflags",
            "+faststart",
            ROOT / "birds-half-speed.mp4",
        ],
        stdin=sp.PIPE,
    )
    wide = sp.Popen(
        FF
        + [
            "-f",
            "rawvideo",
            "-pixel_format",
            "bgr24",
            "-s",
            "1920x578",
            "-r",
            "24",
            "-i",
            "-",
            "-i",
            AUDIO,
            "-t",
            "15",
            "-vf",
            "scale=out_color_matrix=bt709",
            *CODEC,
            *SOUND,
            ROOT / "side-by-side.mp4",
        ],
        stdin=sp.PIPE,
    )
    for q in range(360):
        views = [cap.read()[1] for cap in caps]
        assert all(v is not None for v in views)
        wide.stdin.write(
            np.hstack(
                [
                    np.vstack(
                        [
                            title(960, name),
                            cv.resize(f, (960, 540), interpolation=cv.INTER_AREA),
                        ]
                    )
                    for f, name in zip(views, names)
                ]
            ).tobytes()
        )
        if q >= 268:
            continue
        rows = []
        for name, view, boxes in zip(names, views, (a, b)):
            panels = []
            for j, label in enumerate(["Wall", "Nearest", "Rear", "Right"]):
                box = boxes.get((q, j))
                tile = (
                    detail(view, box) if box else np.full((148, 182, 3), 20, np.uint8)
                )
                panels.append(
                    np.vstack(
                        [
                            title(364, f"{name}   {label}   {q / 24:.2f} s"),
                            cv.resize(tile, (364, 296)),
                        ]
                    )
                )
            rows.append(np.hstack(panels))
        writer.stdin.write(np.vstack(rows).tobytes())
        if q in (103, 107, 115, 156, 229, 235):
            j = {103: 0, 107: 0, 115: 1, 156: 3, 229: 0, 235: 1}[q]
            sheet.append(np.vstack([row[:, j * 364 : (j + 1) * 364] for row in rows]))
    for enc in [writer, wide]:
        enc.stdin.close()
        assert enc.wait() == 0
    for cap in caps:
        cap.release()
    cv.imwrite(
        str(ROOT / "comparison.png"),
        np.vstack([np.hstack(sheet[:3]), np.hstack(sheet[3:])]),
    )


if __name__ == "__main__":
    publish()
    info = verify(OUTPUT)
    verify(ROOT / "control.mp4")
    compare()
    (ROOT / "video.json").write_text(json.dumps(info, indent=2))
