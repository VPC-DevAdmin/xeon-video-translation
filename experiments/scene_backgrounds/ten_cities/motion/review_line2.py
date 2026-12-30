"""Five-second, frame-locked review of NearTram B and the Wan departure.

Run inside the take directory alongside ../B-wire. Use one English soundtrack.
"""

import hashlib
import json
import subprocess as sp
from pathlib import Path

import cv2 as cv
import numpy as np


def run(*args):
    return sp.check_output([str(x) for x in args])


def audit(path):
    streams = json.loads(
        run("ffprobe", "-v", "error", "-show_streams", "-of", "json", path)
    )["streams"]
    v, a = streams
    assert (v["width"], v["height"], v["r_frame_rate"], int(v["nb_frames"])) == (
        1920,
        1080,
        "24/1",
        120,
    )
    assert float(v["duration"]) == 5 and abs(float(a["duration"]) - 5) < 0.002
    return hashlib.sha256(
        run(
            "ffmpeg",
            "-v",
            "error",
            "-i",
            path,
            "-map",
            "0:a",
            "-c",
            "copy",
            "-f",
            "adts",
            "-",
        )
    ).hexdigest()


def label(im, text, x, y):
    cv.putText(
        im, text, (x, y), cv.FONT_HERSHEY_SIMPLEX, 0.81, (230, 237, 245), 2, cv.LINE_AA
    )


def review():
    refined = "enamel_reduction" in json.loads(Path("line2.json").read_text())
    b = Path("../wan-b-02" if refined else "../B-wire")
    reference = b / "Wan-English.mp4" if refined else Path("B-English.mp4")
    base = json.loads((b / "Budapest.scene.json").read_text())
    wan = json.loads(Path("Budapest.scene.json").read_text())
    for k in (
        "profile",
        "start",
        "plate_start",
        "depth_sha256",
        "plate_sha256",
        "analysis",
    ):
        assert base[k] == wan[k], k
    assert wan["profile"]["scale"] == 1
    assert np.allclose(
        np.loadtxt(b / "interaction.csv", delimiter=","),
        np.loadtxt("interaction.csv", delimiter=","),
        rtol=1e-5,
    )
    assert not wan["treatment"]["ferry_enabled"]
    ff = ["ffmpeg", "-loglevel", "error", "-y"]
    enc = [
        "-c:v",
        "libx264",
        "-crf",
        "10",
        "-preset",
        "veryfast",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
    ]
    if refined:
        assert base["treatment"]["name"] == "NearTram-B-wan02"
        assert wan["treatment"]["name"] == "NearTram-B-wan03"
        assert (
            base["treatment"]["wan_departure"]["path"]
            == wan["treatment"]["wan_departure"]["path"]
        )
        run(
            *ff,
            "-i",
            "Budapest.mp4",
            "-i",
            reference,
            "-map",
            "0:v",
            "-map",
            "1:a",
            "-vf",
            "trim=end_frame=120,setpts=PTS-STARTPTS",
            "-t",
            "5",
            *enc,
            "-c:a",
            "copy",
            "Wan-English.mp4",
        )
    clips = (
        [cv.VideoCapture(str(reference)), cv.VideoCapture("Wan-English.mp4")]
        if refined
        else []
    )
    for source, out in (
        []
        if refined
        else [
            (b / "Budapest-English.mp4", "B-English.mp4"),
            ("Budapest.mp4", "Wan-English.mp4"),
        ]
    ):
        run(
            *ff,
            "-i",
            source,
            "-i",
            b / "Budapest-English.mp4",
            "-map",
            "0:v",
            "-map",
            "1:a",
            "-vf",
            "trim=end_frame=120,setpts=PTS-STARTPTS",
            "-t",
            "5",
            *enc,
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-ar",
            "48000",
            out,
        )
        clips.append(cv.VideoCapture(out))
    common = [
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
        str(reference),
        "-map",
        "0:v",
        "-map",
        "1:a",
        "-c:a",
        "copy",
    ]
    names = ["Compare.mp4", "Tram-detail.mp4"]
    procs = [sp.Popen(ff + common + enc + [name], stdin=sp.PIPE) for name in names]
    tags = (
        ["02   /   Current Wan", "03   /   Refined Wan"]
        if refined
        else ["B   /   Original", "Wan2.2   /   Departure"]
    )
    diffs = []
    for n in range(120):
        imgs = [cap.read()[1] for cap in clips]
        diffs.append(
            [n, cv.absdiff(*imgs)[148:330, 827:973].mean(), cv.absdiff(*imgs).mean()]
        )
        board = np.full((1080, 1920, 3), (24, 21, 19), np.uint8)
        detail = board.copy()
        # Show both sides at native 1080p sampling, without covering the presenter.
        for idx, (im, tag) in enumerate(zip(imgs, tags)):
            x = 960 * idx
            label(board, tag, x + 20, 39)
            label(board, f"{n / 24:.2f} s", x + 829, 39)
            board[60:600, x : x + 960] = cv.resize(
                im, (960, 540), interpolation=cv.INTER_AREA
            )
            # Follow the trailing cab from the entry side to the exit side.
            t = np.clip((n - 32) / 24, 0, 1)
            left = round(960 * t * t * (3 - 2 * t))
            board[652:1080, x : x + 960] = im[225:653, left : left + 960]
            if refined:
                label(board, "Left and right wheels   /   fixed crops", x + 20, 635)
                board[652:, x : x + 478] = im[548:976, :478]
                board[652:, x + 482 : x + 960] = im[548:976, -478:]
                board[652:, x + 478 : x + 482] = 24
            else:
                label(board, "Cab & glass   /   1:1", x + 20, 635)
            # Fixed splits avoid confusing a review pan with a camera defect.
            label(detail, tag, x + 20, 39)
            for j, (side, offset) in enumerate(
                [("Left of Parth", 0), ("Right of Parth", 1440)]
            ):
                col = x + j * 480
                label(detail, side, col + 20, 87)
                detail[112:950, col : col + 480] = im[128:966, offset : offset + 480]
                cv.line(detail, (col, 112), (col, 949), (24, 21, 19), 3)
            label(
                detail, "Fixed crops   /   1:1   /   " + f"{n / 24:.2f} s", x + 20, 1008
            )
        for proc, frame in zip(procs, [board, detail]):
            proc.stdin.write(frame.tobytes())
        if n in (6, 33, 57, 72, 102):
            cv.imwrite(f"pair-{n:03}.jpg", board, [cv.IMWRITE_JPEG_QUALITY, 95])
            cv.imwrite(f"wan-{n:03}.png", imgs[1])
    for cap in clips:
        cap.release()
    for proc in procs:
        proc.stdin.close()
        assert proc.wait() == 0
    hashes = {audit(name) for name in [reference, "Wan-English.mp4", *names]}
    assert len(hashes) == 1
    if refined:
        run(
            *ff,
            "-i",
            "Tram-detail.mp4",
            "-an",
            "-vf",
            "trim=end_frame=78,setpts=2*(PTS-STARTPTS),fps=24",
            *enc,
            "Tram-half-speed.mp4",
        )
    np.savetxt("compare.csv", diffs, delimiter=",", header="n,face_mae,frame_mae")
    print("120 frames at 24 Hz, 100% Parth, identical English audio", hashes)
    print("face, frame MAE", np.mean(diffs, axis=0), np.mean(diffs[-12:], axis=0))


if __name__ == "__main__":
    review()
