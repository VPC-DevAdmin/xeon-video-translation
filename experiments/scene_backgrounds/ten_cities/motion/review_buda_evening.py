"""Run in near-tram/wan-b-04 with --facades for C and D, otherwise A and B."""

import hashlib
import json
import subprocess as sp
import sys
from pathlib import Path

import cv2 as cv
import numpy as np

from review_line2 import label, run

BASE = Path("../wan-b-03")
REF = BASE / "Budapest-Wan03-English-15s.mp4"
FF = ["ffmpeg", "-v", "error", "-y"]


def audit(path):
    v, a = json.loads(
        run("ffprobe", "-v", "error", "-show_streams", "-of", "json", path)
    )["streams"]
    assert (v["width"], v["height"], v["r_frame_rate"], int(v["nb_frames"])) == (
        1920,
        1080,
        "24/1",
        360,
    )
    assert float(v["duration"]) == float(a["duration"]) == 15
    return hashlib.sha256(
        run(*FF, "-i", path, "-map", "0:a", "-c", "copy", "-f", "adts", "-")
    ).hexdigest()


def review(facades=False):
    manifest = json.loads((BASE / "Budapest.scene.json").read_text())
    assert (
        manifest["profile"]["scale"] == 1
        and manifest["treatment"]["name"] == "NearTram-B-wan03"
    )
    clips = [REF]
    for name in "CD" if facades else "AB":
        src = Path(name)
        data = json.loads((src / "Budapest.scene.json").read_text())
        assert data["treatment"]["name"] == "NearTram-B-wan04" + name
        for k in ("profile", "analysis", "start", "plate_start", "depth_sha256"):
            assert manifest[k] == data[k], k
        for k in ("wan_departure", "near_pest", "presenter_plate", "ferry_enabled"):
            assert data["treatment"][k] == manifest["treatment"][k], k
        assert bool(data["treatment"]["buda_tram"]) == (name == "B")
        for k in ("passC-a.mp4", "exitD-a.mp4", "line2.json", "line2_mechanics.py"):
            assert data["source_assets"][k] == manifest["source_assets"][k], k
        for k in ("interaction.csv", "window.csv", "axles.csv"):
            assert np.allclose(
                np.loadtxt(BASE / k, delimiter=","),
                np.loadtxt(src / k, delimiter=","),
                atol=1e-5,
            ), k
        dest = f"Budapest-04{name}-English.mp4"
        run(
            *FF,
            "-i",
            src / "Budapest.mp4",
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
            dest,
        )
        clips.append(dest)
    readers = [cv.VideoCapture(str(p)) for p in clips]
    board = np.full((1080, 1920, 3), (24, 22, 21), "uint8")
    titles = [
        "03   /   Baseline",
        "04A   /   Lights",
        "04B   /   Lights + distant tram",
    ]
    dest = "Budapest-far-bank-comparison.mp4"
    if facades:
        titles = ["Wan 03", "04C", "04D"]
        dest = "Budapest-buildings-comparison.mp4"
    proc = sp.Popen(
        FF
        + [
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            "1920x1080",
            "-r",
            "24",
            "-i",
            "-",
            "-i",
            str(REF),
            "-map",
            "0:v",
            "-map",
            "1:a",
            "-c:a",
            "copy",
            "-c:v",
            "libx264",
            "-crf",
            "12",
            "-preset",
            "veryfast",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            dest,
        ],
        stdin=sp.PIPE,
    )
    rows = []
    for n in range(360):
        frames = [r.read()[1] for r in readers]
        for i, (f, title) in enumerate(zip(frames, titles)):
            if facades:
                top = i * 360
                board[top : top + 360] = [25, 22, 19]
                label(board, title, 28, top + 116)
                label(board, ["Baseline", "Subtle", "Stronger"][i], 28, top + 165)
                label(board, f"{n / 24:.1f}s", 28, top + 282)
                for left, width, start in [(192, 1000, 0), (1200, 720, 1110)]:
                    region = f[24:276, start : start + width * 252 // 350]
                    board[top + 5 : top + 355, left : left + width] = cv.resize(
                        region, (width, 350), interpolation=cv.INTER_CUBIC
                    )
                continue
            x = i * 640
            board[:58, x : x + 640] = (24, 22, 21)
            label(board, title, x + 14, 37)
            label(board, f"{n / 24:.1f}s", x + 535, 37)
            board[58:418, x : x + 640] = cv.resize(
                f, (640, 360), interpolation=cv.INTER_AREA
            )
            board[440:, x : x + 640] = f[0:640, :640]
            board[440:, x : x + 2] = (24, 22, 21)
        proc.stdin.write(board.tobytes())
        if n in [92, 132, 174, 228, 286, 333]:
            cv.imwrite(
                ("facade-" if facades else "review-") + f"{n}.jpg",
                board,
                [cv.IMWRITE_JPEG_QUALITY, 96],
            )
        d1, d2 = [cv.absdiff(frames[j], frames[j + 1]).mean(2) for j in (0, 1)]
        if facades:
            d = cv.absdiff(frames[0], frames[2]).mean(2)
            rows.append(
                [
                    n,
                    d1[110:247, :690].mean(),
                    d[110:247, :690].mean(),
                    d[98:164, 1130:1590].mean(),
                    d[159:266, 828:966].mean(),
                ]
            )
            continue
        rows.append(
            [
                n,
                d1[125:240, :635].mean(),
                d1[380:478, :580].mean(),
                d2[480:528, :535].mean(),
                d2[159:266, 828:966].mean(),
            ]
        )
    proc.stdin.close()
    assert proc.wait() == 0
    for r in readers:
        r.release()
    hashes = {audit(path) for path in [*clips, dest]}
    assert len(hashes) == 1
    np.savetxt(
        "buildings.csv" if facades else "activity.csv",
        rows,
        delimiter=",",
        header="frame,C_castle,D_castle,D_ridge,D_face"
        if facades
        else "frame,castle_vs_03,lights_vs_03,tram_vs_A,face_vs_A",
    )
    print("360 frames, 100 percent, matched lighting, carriage and audio", hashes)
    print(np.round(np.array(rows)[::24], 2))


if __name__ == "__main__":
    review("--facades" in sys.argv)
