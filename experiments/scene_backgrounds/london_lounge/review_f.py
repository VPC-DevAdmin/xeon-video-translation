"""Lounge F shadow direction and motion, using E as the matched control."""

import json
import subprocess as sp
from pathlib import Path

import cv2 as cv
import numpy as np
from deliver_lounge import FF, header, lum, packet, publish, verify
from integration import F_KERNEL, F_OFFSET, F_SHADOW_EV
from review_d import comparison
from scipy.ndimage import gaussian_filter1d

NAMES = ["LoungeE-English.mp4", "LoungeF-English.mp4"]
LABELS = ("E   /   Shadow to image-left", "F   /   Shadow to image-right")


def check_source():
    e, f = [json.loads(Path(f"Lounge{k}.scene.json").read_text()) for k in "EF"]
    for field in (
        "analysis",
        "profile",
        "detail",
        "windows",
        "start",
        "restoration",
        "plate_source",
        "aligned_sha256",
        "badge_sha256",
        "scene",
        "motion",
    ):
        assert e[field] == f[field], field
    assert f["profile"]["scale"] == 0.85 and f["scene"] == "LoungeE"
    assert f["integration"] == dict(
        e["integration"],
        offset=list(F_OFFSET),
        shadow_kernel=F_KERNEL,
        shadow_ev=F_SHADOW_EV,
    )


def measure(e, f, region=np.s_[388:435, 1450:1580]):
    # Use E's unshaded image-right wood for the local reference. On F,
    # find the half-depth point of the shadow on the same scan lines.
    a, b = [lum(v[region]).mean(axis=0) for v in (e, f)]
    drop = gaussian_filter1d(1 - b / a, 3)
    peak = np.argmax(drop)
    crossing = np.minimum.accumulate(drop[peak:])
    edge = (
        np.interp(drop[peak] / 2, crossing[::-1], np.arange(peak, len(drop))[::-1])
        + region[1].start
    )
    # Image-right hair above the ear, sampled higher than its shadow.
    red = e[309:349, 1360:1480, 2].astype("f")
    side = (
        np.median(
            np.argmax(np.diff(gaussian_filter1d(red, 1.8, axis=1), axis=1), axis=1)
        )
        + 1360
    )
    patches = [
        np.s_[369:431, 1155:1195],
        np.s_[388:435, 1454:1478],
        np.s_[168:230, 935:1065],
    ]
    return [side, edge] + [lum(im[p]).mean() for p in patches for im in (e, f)]


def review():
    check_source()
    publish("LoungeF")
    assert packet(NAMES[0], "a") == packet(NAMES[1], "a")
    tracks = []

    def observe(i, frames):
        if i == 101:
            cv.imwrite(
                "EF-shadow.png",
                np.hstack(
                    [
                        np.vstack([header(790, label), f[165:733, 959:1749]])
                        for f, label in zip(frames, LABELS)
                    ]
                ),
            )
        tracks.append(measure(*frames))

    comparison(NAMES, "EF", LABELS, observe)
    values = np.array(tracks)
    result = {
        "median_luma_left_right_control_E_F": np.median(values[:, 2:], axis=0)
        .reshape(3, 2)
        .tolist(),
        "hair_shadow_correlation": float(np.corrcoef(values[:, :2].T)[0, 1]),
        "hair_shadow_range_px": np.ptp(values[:, :2], axis=0).tolist(),
        "hair_shadow_motion_255_to_300_px": (
            values[300, :2] - values[255, :2]
        ).tolist(),
        "max_shadow_step_px": float(abs(np.diff(values[:, 1])).max()),
    }
    print(result)
    Path("lounge-f.json").write_text(json.dumps(result, indent=2))
    close_up("EF", NAMES)


def close_up(pair, names):
    # Full-resolution detail crops with the same presentation timestamps.
    graph = (
        "[0:v]crop=1920:42:0:0[title];"
        "[1:v]crop=960:884:936:160[left];[2:v]crop=960:884:936:160[right];"
        "[left][right]hstack=2[p];[title][p]vstack=2[out]"
    )
    sp.run(
        FF
        + [
            "-i",
            f"{pair}.mp4",
            "-i",
            names[0],
            "-i",
            names[1],
            "-filter_complex",
            graph,
            "-map",
            "[out]",
            "-map",
            "2:a",
            "-c:a",
            "copy",
            "-colorspace",
            "bt709",
            "-pix_fmt",
            "yuv420p",
            "-c:v",
            "libx264",
            "-crf",
            "14",
            "-preset",
            "veryfast",
            "-movflags",
            "+faststart",
            f"{pair}-shadow.mp4",
        ],
        check=True,
    )
    verify(f"{pair}-shadow.mp4", (1920, 926))


if __name__ == "__main__":
    cv.setNumThreads(1)
    review()
