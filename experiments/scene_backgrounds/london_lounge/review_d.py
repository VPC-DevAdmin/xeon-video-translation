"""Deliver a registered C/D comparison and quantify motion in the decoded video."""

import json
import subprocess as sp
from contextlib import ExitStack
from pathlib import Path

import cv2 as cv
import numpy as np
from deliver_lounge import FF, header, lum, packet, publish, reader, verify
from review_c import align

NAMES = ["LoungeC-English.mp4", "LoungeD-English.mp4"]


def deliver():
    c, d = [json.loads(Path(f"Lounge{k}.scene.json").read_text()) for k in "CD"]
    for field in (
        "analysis",
        "profile",
        "windows",
        "detail",
        "start",
        "restoration",
        "aligned_sha256",
        "badge_sha256",
    ):
        assert c[field] == d[field], field
    for key, value in c["integration"].items():
        assert d["integration"][key] == value
    assert d["profile"]["scale"] == 0.85 and c["plate_source"] != d["plate_source"]
    publish("LoungeD")
    assert packet(NAMES[0], "a") == packet(NAMES[1], "a")


def comparison(
    names=NAMES,
    pair="CD",
    labels=("C   /   Original lounge", "D   /   Revised lounge"),
    observer=None,
):
    cmd = FF + [
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        "1920x582",
        "-r",
        "24",
        "-i",
        "-",
        "-i",
        names[1],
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
        f"{pair}.mp4",
    ]
    titles = np.hstack([header(960, text) for text in labels])
    regions = {
        "river": np.s_[745:914, 524:798],
        "wall": np.s_[130:232, 907:1034],
        "table": np.s_[933:965, 319:415],
        "deck": np.s_[610:644, 80:851],
    }
    series = {name: [] for name in regions}
    with ExitStack() as stack:
        reads = [reader(stack, path) for path in names]
        writer = stack.enter_context(sp.Popen(cmd, stdin=sp.PIPE))
        for i in range(360):
            frames = [
                np.frombuffer(r.stdout.read(1920 * 1080 * 3), np.uint8).reshape(
                    1080, 1920, 3
                )
                for r in reads
            ]
            wide = np.vstack(
                [
                    titles,
                    np.hstack(
                        [
                            cv.resize(f, (960, 540), interpolation=cv.INTER_AREA)
                            for f in frames
                        ]
                    ),
                ]
            )
            if i == 101:
                cv.imwrite(f"{pair}.png", wide)
                cv.imwrite(
                    f"{pair}-window.png",
                    np.vstack([titles, np.hstack([f[388:1028, :960] for f in frames])]),
                )
            writer.stdin.write(wide.tobytes())
            stable = [align(f, round(i * 25 / 24) / 25) for f in frames]
            if observer is not None:
                observer(i, stable)
                continue
            for key, region in regions.items():
                series[key].append(np.stack([lum(f[region]) for f in stable]))
        writer.stdin.close()
        assert writer.wait() == 0 and all(r.wait() == 0 for r in reads)
    verify(f"{pair}.mp4", (1920, 582))
    if observer is not None:
        return
    metrics = {
        key: np.std(samples, axis=0).mean(axis=(1, 2)).tolist()
        for key, samples in series.items()
    }
    # Measure moving light contrast relative to the temporal median at the same pixels.
    deck = np.asarray(series["deck"])
    deck -= np.median(deck, axis=0)
    for side, origin, speed in [("headlight", 122, 11.6), ("taillight", 405, -9.8)]:
        samples = []
        for i, frame in enumerate(deck):
            x = origin + speed * round(i * 25 / 24) / 25
            if 270 < x < 345:
                continue
            y = np.interp(x, [64, 269, 405, 499, 740], [550, 549, 546, 549, 552]) - (
                1.6 if speed > 0 else 0.7
            )
            xx, yy = round(x * 1920 / 1672) - 80, round(y * 1080 / 941) - 610
            samples.append(frame[:, yy - 1 : yy + 2, xx - 1 : xx + 2].mean(axis=(1, 2)))
        metrics[side] = np.median(samples, axis=0).tolist()
    print(metrics)
    Path("lounge-d.json").write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    cv.setNumThreads(1)
    deliver()
    comparison()
