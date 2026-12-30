"""Render 24 Hz bird performances on the existing 25 Hz source-analysis grid."""

import csv
import subprocess
import sys
from itertools import islice
from pathlib import Path

import cv2 as cv
import numpy as np
from cut import MARKS, action, flight
from wan_takes import bounds, frames

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "london_e5_source"))
import weather_v17

# The same ground registration in each camera crop. Width refers to the
# original 413 px bill-to-tail feeding pose, independent of head orientation.
STAGES = {
    "walk": (224, 355, 1.14),
    "look": (330, 366, 1.14),
    "feed": (330, 366, 1.14),
    "fly": (391, 609, 0.86),
}
DEST = Path("v18")


def tick(n):
    # The 25 fps source-first pass has one extra sample per second. Select
    # the same ticks as FFmpeg fps=24, without changing shot duration.
    return (2 * n + 1) * 24 // 50


def extract(im):
    x, y, w, h, area = bounds(im)
    if (
        area < 2000
        or x < 2
        or y < 2
        or x + w >= im.shape[1] - 1
        or y + h >= im.shape[0] - 1
    ):
        return None
    x0, y0 = max(0, x - 12), max(0, y - 12)
    b, g, r = cv.split(im[y0 : y + h + 12, x0 : x + w + 12].astype("f"))
    green = g - np.maximum(r, b)
    a = np.clip((109 - green) / 90, 0, 1)
    rgb = cv.merge([b, np.minimum(g, 0.5 * (b + r) + 8), r])
    rgb = 0.68 * rgb + 0.32 * rgb.mean(axis=2, keepdims=True)
    # Low-pass and resize premultiplied pixels together, preserving feather tips.
    sprite = np.dstack(((rgb - 105) * a[:, :, None], a))
    return sprite, x0, y0, x + w * 0.5


class Flock:
    def __init__(self):
        self.takes = {}
        self.log = []

    def get(self, name, i):
        if name not in self.takes:
            self.takes[name] = [extract(im) for im in frames(name)]
        p = self.takes[name][i]
        if p is None:
            raise ValueError(f"Clipped Wan pose {name} {i}")
        return p

    @staticmethod
    def shadow(out, x, y, size, lift):
        strength = np.clip(1 - lift / (size * 1.45), 0, 1)
        if strength <= 0:
            return
        l, r = max(0, int(x - size)), min(out.shape[1], int(x + size))
        top, bottom = max(0, int(y) - 31), min(out.shape[0], int(y) + 32)
        yy, xx = np.ogrid[top:bottom, l:r]
        u = (xx - x) / size
        v = (yy - y) / size
        body = np.exp(-0.5 * ((u / 0.27) ** 2 + (v / 0.066) ** 2))
        toes = np.exp(-0.5 * ((u / 0.115) ** 2 + (v / 0.024) ** 2))
        alpha = 0.25 * body * strength + 0.34 * toes * np.clip(
            1 - lift / (size * 0.12), 0, 1
        )
        patch = out[top:bottom, l:r]
        patch[:] = patch * (1 - alpha[:, :, None])

    def cues(self, q):
        for j in (2, 3, 0, 1):
            spec = action(j, q)
            if spec is not None:
                yield j, MARKS[j], spec

    def draw(self, out, n):
        q = tick(n)
        for j, (X, Y, size, side, lift), spec in self.cues(q):
            name, i, before = spec
            stage = name[:-1]
            p, x0, y0, cx = self.get(name, i)
            ax, ay, zoom = (301, 524, 0.69) if name == "fly4" else STAGES[stage]
            pitch = 0
            scale = size / (413 * zoom)
            x = X - side * before * 963 * scale
            y = Y
            altitude = 0
            if stage == "fly" and q >= lift:
                ax, ay, x, y, depth, pitch = flight(j, q - lift, i)
                scale *= depth
                altitude = max(0, Y - y - size * 0.3)
            shadow = x + (cx - ax) * scale * side if stage == "walk" else x
            self.shadow(out, shadow, Y, size, altitude)

            # The stage remains rigid. Only the global trajectory and perspective
            # scale can change. No temporal RGB blending or anatomical warps.
            h, w = p.shape[:2]
            M = cv.getRotationMatrix2D((0, 0), float(pitch), scale)
            M[0] *= side
            M[:, 2] = np.array([x, y]) + M[:, :2] @ np.array([x0 - ax, y0 - ay])
            corners = M @ np.array([[0, w, 0, w], [0, 0, h, h], [1, 1, 1, 1]])
            l, t = np.floor(corners.min(axis=1)).astype(int) - 2
            r, b = np.ceil(corners.max(axis=1)).astype(int) + 3
            M[:, 2] -= (l, t)
            src = cv.GaussianBlur(p, (0, 0), 0.40 / scale)
            z = cv.warpAffine(src, M, (r - l, b - t), flags=cv.INTER_LINEAR)
            ys, xs = np.where(z[:, :, 3] > 0.35)
            self.log.append(
                (q, j, name, i, l + xs.min(), t + ys.min(), l + xs.max(), t + ys.max())
            )
            L, T, R, B = max(l, 0), max(t, 0), min(r, 1920), min(b, 1080)
            if L >= R or T >= B:
                continue
            z = z[T - t : B - t, L - l : R - l]
            a = z[:, :, 3:]
            color = (
                z[:, :, :3] * (0.73, 0.80, 0.76, 0.72)[j] + a * (89, 77, 83, 87)[j]
            ) * (0.99, 1, 1.02)
            roi = out[T:B, L:R]
            roi[:] = np.clip(roi * (1 - a) + color + 0.5, 0, 255)


def build():
    cv.setNumThreads(2)
    flock = Flock()
    tmp = DEST / "plate.partial.mp4"
    cmd = [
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
        str(tmp),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for n, frame in enumerate(islice(weather_v17.generate(flock), 375)):
            proc.stdin.write(memoryview(frame))
        proc.stdin.close()
        if proc.wait() or n != 374:
            raise RuntimeError("Incomplete London plate")
    with (DEST / "tracks.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["tick", "bird", "take", "index", "left", "top", "right", "bottom"]
        )
        writer.writerows(dict.fromkeys(flock.log))
    tmp.replace(DEST / "plate.mp4")


if __name__ == "__main__":
    build()
