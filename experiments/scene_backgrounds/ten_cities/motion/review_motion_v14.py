"""Run from v14-motion with v13-motion next to it. Inspect decoded deliveries."""

import json
import subprocess as sp
from pathlib import Path

import cv2 as cv
import numpy as np

from review import FF, camera, packet, same_clock
from review_motion_v11 import writer

OLD = Path("../v13-motion/V13Mix")
SOURCE = OLD / "Budapest-English.mp4"
OUTPUT = Path("Budapest-English.mp4")
AREAS = {
    "sky": (30, 20, 140, 89),
    "hillside": (1390, 184, 1550, 240),
    "buildings": (390, 319, 472, 370),
    "forehead": (865, 174, 932, 199),
    "knit": (680, 570, 750, 690),
}


def deliver():
    a, b = [
        json.loads((d / "Budapest.scene.json").read_text()) for d in (OLD, Path("."))
    ]
    for key in (
        "start",
        "profile",
        "analysis",
        "windows",
        "restoration",
        "detail",
        "depth_sha256",
    ):
        assert a[key] == b[key], key
    for key, value in a["treatment"].items():
        if key != "name":
            assert b["treatment"][key] == value, key
    assert b["profile"]["scale"] == 1 and b["treatment"]["name"] == "V14"
    assert np.allclose(
        np.loadtxt(OLD / "interaction.csv", delimiter=","),
        np.loadtxt("interaction.csv", delimiter=","),
        rtol=1e-5,
    )
    sp.run(
        FF
        + [
            "-i",
            "Budapest.mp4",
            "-i",
            str(SOURCE),
            "-map",
            "0:v",
            "-map",
            "1:a",
            "-map_metadata",
            "-1",
            "-c",
            "copy",
            "-movflags",
            "+faststart",
            str(OUTPUT),
        ],
        check=True,
    )


def label(s, w):
    a = np.full((44, w, 3), (36, 26, 16), np.uint8)
    cv.putText(
        a, s, (16, 29), cv.FONT_HERSHEY_SIMPLEX, 0.68, (235, 232, 218), 1, cv.LINE_AA
    )
    return a


def panel(frame, name):
    wide = cv.resize(frame, (960, 540), interpolation=cv.INTER_AREA)
    # Nearest neighbour for pixel inspection, no sharpening or smoothing.
    post = cv.resize(
        frame[548:692, 1760:1920], (480, 432), interpolation=cv.INTER_NEAREST
    )
    bank = cv.resize(
        frame[90:234, 1380:1540], (480, 432), interpolation=cv.INTER_NEAREST
    )
    return np.vstack(
        [
            label(name, 960),
            wide,
            np.hstack([label("Bank   /   3x", 480), label("Right post   /   3x", 480)]),
            np.hstack([bank, post]),
        ]
    )


def residual(gray, prev):
    # Adjacent-frame difference, then a high-pass with unit noise gain.
    # Moving skin and knit can still contain texture. Use these as controls.
    result = []
    for x, y, u, v in AREAS.values():
        delta = gray[y:v, x:u].astype("f") - prev[y:v, x:u]
        lap = cv.Laplacian(delta, cv.CV_32F)[1:-1, 1:-1]
        result.append(lap.std() / np.sqrt(40))
    return result


def review():
    caps = [cv.VideoCapture(str(p)) for p in (SOURCE, OUTPUT)]
    prev = None
    values, levels, peaks = [], [], []
    comparison = "V14-compare.mp4"
    with writer(comparison, 1060) as video:
        for n in range(360):
            frames = [c.read()[1] for c in caps]
            assert all(f.shape == (1080, 1920, 3) for f in frames)
            gray = [cv.cvtColor(f, cv.COLOR_BGR2GRAY) for f in frames]
            if prev is not None:
                values.append([residual(g, p) for g, p in zip(gray, prev, strict=True)])
            levels.append(
                [[g[y:v, x:u].mean() for x, y, u, v in AREAS.values()] for g in gray]
            )
            prev = gray
            z, dx, dy = camera(((2 * n + 1) * 25 // 48) / 25)
            x = round((1871 - 959.5 - 0.1) * z / 1.005 + 959.5 + dx)
            y = round((646 - 539.5 - 0.23) * z / 1.005 + 539.5 + dy)
            peaks.append([g[y - 3 : y + 4, x - 3 : x + 4].max() for g in gray])
            grid = np.hstack(
                [
                    panel(frames[0], "V13Mix   /   Original"),
                    panel(frames[1], "V14   /   Grain and post repair"),
                ]
            )
            video.stdin.write(grid.tobytes())
            if n in (0, 180, 359):
                cv.imwrite(f"compare-{n}.png", grid)
            if n == 180:
                cv.imwrite(
                    "post.png",
                    np.hstack(
                        [
                            np.vstack([label(k, 480), g[-432:, -480:]])
                            for k, g in zip(
                                ("V13Mix", "V14"), np.hsplit(grid, 2), strict=True
                            )
                        ]
                    ),
                )
        assert not any(c.read()[0] for c in caps)
        video.stdin.close()
    assert video.returncode == 0
    for p in (SOURCE, OUTPUT, comparison):
        assert same_clock(p) and packet(p) == packet(SOURCE)
    # Follow the edge, so a white fleck in any one frame fails the check.
    before, after = np.array(peaks).T
    assert np.all(after < before - 10), (before - after).min()
    old, new = np.median(values, axis=0)
    assert new[0] < new[1] and new[0] < new[2]
    assert np.all(new[1:3] > old[1:3] * 1.2)
    assert np.all(np.abs(new[3:] - old[3:]) < 0.1)
    data = {
        "areas": AREAS,
        "median_residual": np.median(values, 0).tolist(),
        "mean_luma": np.mean(levels, 0).tolist(),
        "notch_peak_percentiles": np.percentile(peaks, [0, 50, 100], axis=0).tolist(),
        "thirds": [np.median(v, 0).tolist() for v in np.array_split(values, 3)],
    }
    Path("review.json").write_text(json.dumps(data, indent=2))
    print(data)


if __name__ == "__main__":
    deliver()
    review()
