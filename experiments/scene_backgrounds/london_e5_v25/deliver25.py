"""Publish the V25 comparison in the local shot workspace."""

import json
import shutil
import subprocess as sp
import sys
from contextlib import ExitStack
from pathlib import Path

import cv2 as cv
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "london_e5_v24"))
from review import FF, PHOTO, digest, header, measure, packet, reader, verify

OLD = Path("../v24/V24Mix-Quiet-English.mp4")
NEW = Path("V25-English.mp4")


def deliver():
    old = json.loads(Path("../v24/V24Mix.scene.json").read_text())
    new = json.loads(Path("V25.scene.json").read_text())
    assert new == dict(old, scene="V25", trial=new["trial"])
    assert new["trial"]["falling_leaves"] is False
    assert new["trial"]["branch"] == digest("branch.npz")
    assert new["profile"]["scale"] == 0.85 and new["windows"] == [
        {"start": 437, "end": 812, "edit_sha256": []}
    ]
    prior = Path("with-falls/V25-English.mp4")
    # Reuse the exact V25 soundtrack when it is available and identical
    # to the current stem. Rebuilding from scratch uses the local WAV.
    reuse = (
        prior.is_file()
        and prior.with_suffix(".wav").exists()
        and digest(prior.with_suffix(".wav")) == digest("outdoor.wav")
    )
    sp.run(
        FF
        + [
            "-i",
            "V25.mp4",
            "-i",
            prior if reuse else "outdoor.wav",
            "-map",
            "0:v",
            "-map",
            "1:a",
            "-c:v",
            "copy",
            "-c:a",
            *(["copy"] if reuse else ["aac", "-b:a", "256k"]),
            "-movflags",
            "+faststart",
            "-metadata",
            "comment=V25 | Original English with generated London setting and assisted restoration",
            NEW,
        ],
        check=True,
    )
    verify(NEW)
    if reuse:
        assert packet(NEW, "a") == packet(prior, "a")
    assert packet(NEW, "v") == packet("V25.mp4", "v")
    shutil.copyfile("../v24/badge.npy", "badge.npy")
    measure(NEW, "V25")


def proof():
    def column(key):
        def frame(i):
            if key == "Photo":
                return PHOTO
            prefix = "../v24/" if key == "V24Mix" else ""
            return cv.imread(f"{prefix}{key}-{i}.png")

        a = frame(101)
        return np.vstack(
            [
                header(490, key),
                cv.resize(a, (490, 276), interpolation=cv.INTER_AREA),
                a[218:562, 1080:1570],
                frame(136)[783:1049, 1090:1580],
                a[115:591, 739:1229],
                frame(129)[206:574, 110:600],
            ]
        )

    sheet = np.hstack([column(k) for k in ["V24Mix", "V25", "Photo"]])
    cv.imwrite("compare.png", sheet)
    cv.imwrite("preview.png", sheet[:928])


def motion():
    # Synchronize all columns in one stream, selecting the most relevant
    # inspection area during each event. Audio follows V25 throughout.
    cmd = FF + [
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        "1536x674",
        "-r",
        "24",
        "-i",
        "-",
        "-i",
        NEW,
        "-map",
        "0:v",
        "-map",
        "1:a",
        "-c:a",
        "copy",
        "-vf",
        "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
        "-colorspace",
        "bt709",
        "-c:v",
        "libx264",
        "-crf",
        "15",
        "-preset",
        "veryfast",
        "-threads",
        "4",
        "-movflags",
        "+faststart",
        "V25-comparison.mp4",
    ]
    coords = [[], []]
    with ExitStack() as stack:
        videos = [reader(stack, p) for p in [OLD, NEW]]
        enc = stack.enter_context(sp.Popen(cmd, stdin=sp.PIPE))
        for i in range(360):
            x, y = next(
                pair
                for end, pair in [
                    (50, (100, 0)),
                    (128, (1060, 220)),
                    (168, (1080, 736)),
                    (207, (547, 710)),
                    (268, (733, 206)),
                    (307, (656, 736)),
                    (360, (1060, 220)),
                ]
                if i < end
            )

            def pane(f, key, x=x, y=y):
                return np.vstack(
                    [
                        header(512, key),
                        cv.resize(f, (512, 288), interpolation=cv.INTER_AREA),
                        f[y : y + 344, x : x + 512],
                    ]
                )

            a, b = [
                np.frombuffer(v.stdout.read(1920 * 1080 * 3), np.uint8).reshape(
                    1080, 1920, 3
                )
                for v in videos
            ]
            for j, f in enumerate([a, b]):
                im = cv.cvtColor(f[:165, 206:415], cv.COLOR_BGR2GRAY)
                if i == 0 and j == 0:
                    mask = np.uint8(im < 152) * 255
                    features = cv.goodFeaturesToTrack(im, 70, 0.03, 7, mask=mask)
                    ref = im
                points, status, error = cv.calcOpticalFlowPyrLK(
                    ref, im, features, None, winSize=(17, 17), maxLevel=1
                )
                points[(status == 0) | (error > 13)] = np.nan
                coords[j].append(points[:, 0])
            enc.stdin.write(
                np.hstack(
                    [pane(a, "V24Mix"), pane(b, "V25"), pane(PHOTO, "Photo / still")]
                ).tobytes()
            )
        enc.stdin.close()
        assert enc.wait() == 0 and all(v.wait() == 0 for v in videos)
    verify("V25-comparison.mp4", (1536, 674))
    for key, pts in zip(["V24Mix", "V25"], coords):
        # Include camera drift. Report the 90th percentile of tracked
        # feature ranges, excluding unreliable tracks.
        p = np.array(pts)
        p = p[:, np.isfinite(p).all(2).sum(0) > 320]
        span = np.nanpercentile(p, 99, axis=0) - np.nanpercentile(p, 1, axis=0)
        print(
            key, "branch p90 xy", np.percentile(span, 90, axis=0), "features", len(span)
        )


if __name__ == "__main__":
    cv.setNumThreads(1)
    deliver()
    proof()
    motion()
