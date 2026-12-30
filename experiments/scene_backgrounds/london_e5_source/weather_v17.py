"""Rebuild the existing V8B plate from its E5 Wan takes, before presenter placement.

Run in london-e5-05 with the calibrated v8/wind.py, v7b actors and Wan assets.
"""

import subprocess
import sys
from pathlib import Path

import cv2 as cv
import numpy as np


def generate(flock=None):
    sys.path.insert(0, str(Path("v8").resolve()))
    import wind as w

    e = w.e
    _, branch, river, _, _ = e.prepare()
    if flock is None:
        flock = w.Cast()
    # Drive the clouds in one direction for the full shot. Extract broad
    # luminance structure from the unobstructed section of the Wan sky.
    cloud = []
    for frame in e.read("sky"):
        light = frame[5:135, 240:340].astype("f").mean(2)
        cloud.append(cv.GaussianBlur(light, (0, 0), 4))
    sky = e.region("sky")
    matte = e.mask(
        "sky",
        [
            (235, 0),
            (732, 0),
            (724, 229),
            (660, 150),
            (621, 125),
            (537, 214),
            (494, 296),
            (368, 294),
            (322, 177),
            (240, 124),
        ],
        11,
    )
    matte *= np.clip((e.base[sky].min(2).astype("f") - 184) / 32, 0, 1)
    # Protect the crown of the bridge and the foliage laid on top later.
    original = e.base[sky].astype("f")
    xx, yy = np.meshgrid(
        np.linspace(16, 98, 560, dtype="f"), np.linspace(1, 128, 315, dtype="f")
    )
    water = e.region("river")
    weather = []
    # Use original tiny vehicle sprites, with a bit more separation against
    # the haze, retaining the lane clipping and two-way movement.
    for car in w.cars:
        car *= np.minimum(1.19, 0.97 / np.maximum(0.001, car[:, :, 3:]))
    for n, t in enumerate(w.time):
        out = e.base.copy()
        w.road(out, t)
        force = w.wind(t)
        phase = w.phase[n]
        light = e.sample(cloud, t * 0.165)
        shift = 10 * t / 30 + 0.18 * phase
        field = cv.remap(light, xx - np.float32(shift), yy, cv.INTER_CUBIC)
        delta = np.clip(1.12 * (field - np.mean(field)), -13, 13)
        out[sky] = np.clip(original + (matte * delta)[:, :, None] + 0.5, 0, 255)
        # Dissolve the tail into the next take. Modulate the ripples with
        # the same gusts as the canopy, floor and stereo bed.
        q = (0.93 * t + 0.13 * phase) % 4.25
        river(out, q + 0.72)
        first = out[water].astype("f")
        if q < 0.70:
            out[water] = e.base[water]
            river(out, q + 4.25)
            a = w.ease(q / 0.70)
            first = a * first + (1 - a) * out[water]
        ref = e.base[water].astype("f")
        out[water] = np.clip(
            ref + np.clip((first - ref) * (1.6 + 0.48 * force), -29, 29) + 0.5, 0, 255
        )
        branch(out, 2.49 - 2.46 * np.cos(phase))
        w.scatter(out, t, True)
        if n < 280:
            flock.draw(out, n)
        weather.append([t, force])
        yield out
    np.savetxt("v17/gusts.csv", weather, delimiter=",", fmt="%.8f")


if __name__ == "__main__":
    Path("v17").mkdir(exist_ok=True)
    target = Path("v17/continuity.mp4")
    partial = target.with_suffix(".partial.mp4")
    command = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        "1920x1080",
        "-r",
        "25",
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-crf",
        "12",
        "-threads",
        "5",
        "-preset",
        "fast",
        "-pix_fmt",
        "yuv420p",
        str(partial),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as proc:
        for n, frame in enumerate(generate()):
            proc.stdin.write(memoryview(frame))
        proc.stdin.close()
        if proc.wait() or n != 749:
            raise RuntimeError("Incomplete weather pass")
    partial.replace(target)
