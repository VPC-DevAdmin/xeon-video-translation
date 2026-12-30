"""Deliver and check V18 against the existing English V17 master."""

import json
import subprocess as sp
from pathlib import Path

import cv2 as cv
import numpy as np

from review import FF
from review_motion_v15 import OUTPUT, deliver, frame, label, review
from review_motion_v16 import inspect
from review_motion_v17 import river


def transitions(path):
    """Compare adjacent frames after compensating for nominal cabin travel.

    Use the aft cabin behind the left post after 2s, clear of the
    presenter through the final join. Include edge frames for all joins.
    """
    cap = cv.VideoCapture(str(path))
    strips = []
    for n in range(288):
        ok, f = cap.read()
        assert ok
        if n >= 60:
            x = 225 + (n - 96) * 29.55 / 24
            strips.append(cv.getRectSubPix(frame(f, n), (60, 52), (x, 131)))
    cap.release()
    luma = np.stack(strips).astype("f") @ np.float32([0.114, 0.587, 0.299])
    delta = abs(np.diff(luma, axis=0))
    t = np.arange(61, 288)
    join = np.any(
        (t[:, None] >= [87, 174, 261]) & (t[:, None] <= [101, 188, 275]), axis=1
    )
    out = {}
    for zone, patch in (("cabin", delta[:, 5:31]), ("water", delta[:, 40:])):
        d = patch.mean(axis=(1, 2))
        out[zone] = {
            "ordinary_p95": float(np.percentile(d[~join], 95)),
            "overlap_p95": float(np.percentile(d[join], 95)),
            "peak": float(d.max()),
            "peak_frame": int(t[d.argmax()]),
        }
    return out


def follow(versions, output="Ferry-tracked-4-9s.mp4"):
    """Cancel the same smooth pan and nominal boat travel in both versions.

    Avoid optical flow or local warps here. A momentary hesitation or jump
    in the model's ferry should still be visible in the tracking view.
    """
    inputs = [cv.VideoCapture(str(path)) for _, path in versions]
    cmd = FF + [
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        "1680x844",
        "-r",
        "24",
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-preset",
        "veryfast",
        "-crf",
        "12",
        "-movflags",
        "+faststart",
        output,
    ]
    try:
        with sp.Popen(cmd, stdin=sp.PIPE) as proc:
            for n in range(216):
                pair = []
                for cap, (version, _) in zip(inputs, versions, strict=True):
                    ok, f = cap.read()
                    assert ok
                    if n < 96:
                        continue
                    center = (43 + 29.55 * n / 24 + 174, 116)
                    crop = cv.getRectSubPix(frame(f, n), (560, 126), center)
                    pair.extend(
                        [
                            label(
                                f"{version}    /    Following the ferry    /    {n / 24:05.2f} s    /    3x, real time",
                                1680,
                            ),
                            cv.resize(crop, (1680, 378), interpolation=cv.INTER_CUBIC),
                        ]
                    )
                if pair:
                    view = np.vstack(pair)
                    proc.stdin.write(view.tobytes())
                    if n == 135:
                        cv.imwrite("ferry-tracked.png", view)
            proc.stdin.close()
            assert proc.wait() == 0
    finally:
        for cap in inputs:
            cap.release()


if __name__ == "__main__":
    old = Path("../v17-motion")
    deliver(old, "V18")
    review(old / OUTPUT, ("V17", "V18"), max_travel=2.4, report_only=True)
    views = []
    data = {}
    versions = (("V17", old / OUTPUT), ("V18", OUTPUT))
    follow(versions)
    for version, path in versions:
        data[version], image = inspect(path)
        data[version]["motion_compensated_step"] = transitions(path)
        data[version]["waterline_quarter_second_median_change"] = river(path)
        views.extend(
            [
                label(version + "    /    Cabin aligned, 3 to 9 seconds averaged", 920),
                image,
            ]
        )
    cv.imwrite("aligned.png", np.vstack(views))
    Path("waterline.json").write_text(json.dumps(data, indent=2))
    print(data)
    sp.run(
        FF
        + [
            "-i",
            "Ferry-closeup.mp4",
            "-ss",
            "4",
            "-t",
            "5",
            "-an",
            "-c:v",
            "libx264",
            "-crf",
            "12",
            "-preset",
            "veryfast",
            "-movflags",
            "+faststart",
            "Ferry-4-9s.mp4",
        ],
        check=True,
    )
