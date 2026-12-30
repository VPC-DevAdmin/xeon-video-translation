"""Verify and summarize the encoded London E5 review set."""

import json
import shutil
import subprocess as sp
from pathlib import Path

import cv2 as cv
import numpy as np
from publish import BASE, FF, FILES, LABELS, packet, verify


def course(a):
    patch = a[0:123, 1000:1160].mean(2)
    signal = (patch - patch.mean(0)) * np.hanning(len(patch))[:, None]
    spectrum = (abs(np.fft.rfft(signal, n=2048, axis=0)) ** 2).mean(1)
    freq = np.fft.rfftfreq(2048)
    return float(1 / freq[(spectrum * ((freq > 1 / 21) & (freq < 1 / 10))).argmax()])


def floor(path):
    samples = np.frombuffer(
        sp.check_output(FF + ["-i", path, "-vn", "-f", "f32le", "-ac", "2", "-"]),
        np.float32,
    )
    levels = 10 * np.log10(
        (samples[:1440000].reshape(-1, 2400, 2) ** 2).mean((1, 2)) + 1e-15
    )
    return float(np.percentile(levels, 5))


def summarize():
    table = {}
    a = packet(BASE, "a")
    v = packet(BASE, "v")
    regions = []
    for name, path in zip([*LABELS, "photo"], [*FILES, None], strict=True):
        img = cv.imread(name + "-full.png")
        row = {"brick_pitch": course(img)}
        tile = np.hstack(
            [
                img[219:438, 1165:1455],
                img[180:399, 490:720],
                img[0:219, 248:468],
                img[33:252, 1005:1215],
                img[847:1066, 616:852],
            ]
        )
        cv.putText(
            tile,
            name,
            (8, 39),
            cv.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            1,
            cv.LINE_AA,
        )
        regions.append(tile)
        if path:
            verify(path)
            if name != "V21":
                verify(name + "-comparison.mp4", (1536, 674))
                assert Path(name + "-comparison.png").is_file()
                assert packet(name + "-comparison.mp4", "a") == packet(path, "a")
            row.update(json.loads(Path(name + "-measures.json").read_text()))
            row.update(
                audio_floor=floor(path),
                same_audio=packet(path, "a") == a,
                same_picture=packet(path, "v") == v,
            )
            assert row["same_picture"] == (name in ("V21", "V22F"))
            assert row["same_audio"] == (
                name not in ("V22F", "V22Mix", "V22Select", "V22Pier")
            )
        table[name] = row
        print(
            name,
            *[
                round(row[k], 2)
                for k in [
                    "brick_pitch",
                    "seam",
                    "water103",
                    "hair_blue",
                    "shoulder_blue",
                    "brick_step_max",
                    "audio_floor",
                ]
                if k in row
            ],
            round(row["face"]["step"], 3) if path else "",
        )
    verify("V22Mix-quiet-English.mp4")
    assert packet("V22Mix-quiet-English.mp4", "v") == packet("V22Mix-English.mp4", "v")
    assert packet("V22Mix-quiet-English.mp4", "a") == packet(
        "V22Select-English.mp4", "a"
    )
    assert packet("V22Pier-English.mp4", "a") == packet("V22Select-English.mp4", "a")
    pair = []
    for label, name in [
        ("Before   /   V22Select", "V22Select"),
        ("After   /   V22Pier", "V22Pier"),
    ]:
        frame = cv.imread(name + "-full.png")
        roi = frame[:329, 924:1580]
        bar = np.full((42, 656, 3), (41, 30, 20), np.uint8)
        cv.putText(
            bar,
            label,
            (18, 28),
            cv.FONT_HERSHEY_SIMPLEX,
            0.68,
            (233, 240, 243),
            1,
            cv.LINE_AA,
        )
        pair.append(np.vstack([bar, roi]))
    cv.imwrite("bracket.png", np.hstack(pair))
    cap = cv.VideoCapture("V22Pier-English.mp4")
    clearance = []
    for _ in range(360):
        ok, f = cap.read()
        assert ok
        # Use a sustained dark run to reject individual courses and the mounting shadow.
        a = f[196:301, 1296:1359].mean(2)
        dark = (a < 46).sum(1) > 15
        row = np.flatnonzero(np.convolve(dark, np.ones(11), mode="valid") >= 10)
        assert len(row)
        clearance.append(int(row[0]) + 9)
    cap.release()
    table["V22Pier"]["minimum_visible_gap_px"] = min(clearance)
    print("gap range", min(clearance), max(clearance))
    Path("summary.json").write_text(json.dumps(table, indent=2, allow_nan=False))
    cv.imwrite("regions.png", np.vstack(regions))
    shutil.copyfile(Path(__file__).with_name("review.html"), "index.html")


if __name__ == "__main__":
    summarize()
