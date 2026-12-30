"""Rebuild the E5 motion plates locally, keeping original Wan actor takes."""

import subprocess as sp
import sys
from contextlib import ExitStack
from pathlib import Path

import cv2 as cv
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "london_e5_v18"))
from plate import Flock, weather_v17


def blur(a, s):
    return cv.GaussianBlur(a, (0, 0), s)


def poly(shape, points, soft=1):
    a = np.zeros(shape[:2], dtype="f")
    cv.fillPoly(a, [np.int32(points)], 1)
    return blur(a, soft)


def material(frame):
    """Keep lighting, arches, structural joints and contact lines in screen space."""
    atlas = cv.imread(str(HERE / "warehouse.png"))
    assert atlas.shape == (1254, 1254, 3)
    img = frame.astype("f")
    y, x = np.indices(frame.shape[:2], dtype="f")
    # Masonry mapped to 12px courses. Break repetition by offsetting each 24-course run.
    wall = poly(
        img.shape,
        [
            (758, 0),
            (1734, 0),
            (1723, 54),
            (1807, 210),
            (1807, 710),
            (866, 710),
            (861, 693),
            (813, 690),
            (811, 574),
            (799, 569),
            (757, 542),
        ],
    )

    def exclude(p):
        nonlocal wall
        wall *= 1 - poly(img.shape, p, 1.2)

    exclude([(819, 0), (861, 0), (861, 700), (821, 700)])
    exclude([(877, 0), (949, 0), (953, 235), (879, 235)])
    exclude([(1217, 0), (1300, 0), (1258, 78), (1258, 234), (1184, 234), (1184, 48)])
    exclude([(1437, 182), (1469, 182), (1469, 553), (1437, 553)])
    exclude([(1421, 520), (1731, 520), (1731, 563), (1421, 563)])
    exclude([(754, 523), (788, 523), (802, 541), (795, 565), (750, 568)])
    exclude([(806, 113), (874, 113), (874, 146), (806, 146)])
    for shift in [0, 489]:
        exclude(
            [
                (shift + a, b)
                for a, b in [
                    (952, 154),
                    (1022, 119),
                    (1115, 111),
                    (1196, 123),
                    (1228, 159),
                    (1228, 213),
                    (1212, 213),
                    (1212, 523),
                    (1233, 523),
                    (1233, 565),
                    (951, 565),
                    (951, 523),
                    (970, 523),
                    (970, 212),
                    (952, 213),
                ]
            ]
        )
    wall *= np.clip((img.mean(2) - 14) / 19, 0, 1)
    # Normalized local illumination keeps dark steel and the window recesses out.
    shade = blur(img * wall[:, :, None], 12) / np.maximum(
        0.02, blur(wall, 12)[:, :, None]
    )
    ty = y + 0.004 * (x - 1270) + 5
    u = ((x - 730) * 2.55 + np.floor(ty / 288) * 349) % 1238 + 8
    v = 23 + (ty % 288) * 528 / 288
    brick = blur(atlas[:620].astype("f"), 0.78)
    sample = cv.remap(brick, u, v, cv.INTER_LINEAR)
    rel = sample / np.maximum(40, blur(sample, 22)) - 1
    shaded = shade * (1 + 0.83 * rel)
    result = img + wall[:, :, None] * 0.95 * (shaded - img)
    # Planar projection about the ground vanishing point. Keep slab edges and dirt.
    paving = poly(
        img.shape,
        [(827, 759), (1798, 759), (1896, 804), (1920, 812), (1920, 1080), (523, 1080)],
        4,
    )
    stone = atlas[650:1240].astype("f")
    relief = stone - blur(stone, 11)
    z = 360 / np.maximum(220, y - 508)
    grain = cv.remap(
        relief,
        (x - 1088) * z,
        950 * z,
        cv.INTER_LINEAR,
        borderMode=cv.BORDER_REFLECT_101,
    )
    l = img.mean(2)
    keep = np.clip((l - 47) / 48, 0, 1) * np.clip(1 - abs(l - blur(l, 4)) / 30, 0, 1)
    result += (paving * keep)[:, :, None] * (
        0.68 * (blur(img, 1.8) - img) + 0.46 * grain
    )
    # Recessed parapet face has the same vanishing point as the coping.
    flank = poly(
        img.shape, [(0, 808), (788, 590), (806, 728), (466, 1080), (0, 1080)], 5
    )
    result += 0.46 * flank[:, :, None] * (blur(img, 1.6) - img)
    return np.rint(result - img).astype(np.int16)


class Weather:
    def __init__(self, e):
        self.e = e
        self.clean = e.plate("E-plate.png")
        self.branch = e.read("branch")
        self.sky = e.read("sky")
        a = self.clean[:520, 192:758]
        # Mask stonework, spires and suspension cables by geometry and color.
        self.sky_mask = blur(np.clip((a.min(2).astype("f") - 186) / 24, 0, 1), 1.15)
        self.sky_mask *= poly(
            a.shape,
            [
                (0, 0),
                (560, 0),
                (560, 397),
                (515, 342),
                (512, 244),
                (456, 147),
                (427, 144),
                (365, 248),
                (364, 297),
                (171, 311),
                (170, 277),
                (107, 186),
                (96, 186),
                (32, 279),
                (32, 370),
                (0, 398),
            ],
            2.2,
        )
        self.clouds = [blur(a[:139, 242:342].astype("f").mean(2), 4) for a in self.sky]
        self.sy, self.sx = np.indices(self.sky_mask.shape, dtype="f")
        # Extend the non-repeating ripple field beyond the original river crop.
        water = self.clean[585:685, 255:620]
        self.water = water.astype("f")
        self.wm = poly(
            water.shape, [(10, 44), (100, 37), (224, 24), (222, 47), (10, 92)], 1.3
        )
        self.wm += poly(water.shape, [(258, 24), (349, 13), (349, 22), (260, 42)], 1)
        self.wm *= np.clip((water.mean(2) - 78) / 45, 0, 1)
        self.wy, self.wx = np.indices(water.shape[:2], dtype="f")
        self.waterframes = e.read("river")
        self.noise = np.random.default_rng(22).normal(0, 1, (160, 600)).astype("f")
        self.noise = cv.GaussianBlur(self.noise, (0, 0), 6, sigmaY=0.82) * 8

    def update(self, out, t, phase, force):
        sky = self.clean[:520, 192:758].astype("f")
        light = self.e.sample(self.clouds, t * 0.27)
        field = cv.remap(
            light,
            19 + self.sx * 0.136 - t * 0.85,
            self.sy * 0.258,
            cv.INTER_CUBIC,
            borderMode=cv.BORDER_REFLECT_101,
        )
        delta = np.clip(field - field.mean(), -12, 12) * self.sky_mask
        out[:520, 192:758] = np.clip(sky + delta[:, :, None] + 0.5, 0, 255)
        # Constrain the excursion using a shorter middle section of the Wan take.
        f = self.e.sample(self.branch, 2.94 - 1.04 * np.cos(phase)).astype("f")
        b, _g, r = cv.split(f)
        a = np.clip((r - b - 12) / 32, 0, 1)
        a[:, 97:] = np.maximum(a[:, 97:], np.clip((185 - b[:, 97:]) / 64, 0, 1))
        a[:, :48] = 0
        a[156:] = 0
        a = blur(a, 0.52)
        roi = out[:198, 100:452]
        # Blend premultiplied leaves directly over this frame's moving sky.
        coverage = blur(a, 0.76)
        roi[:] = np.clip(
            blur(f * a[:, :, None], 0.76) + roi * (1 - coverage[:, :, None]) + 0.5,
            0,
            255,
        )
        # The original native take supplies one continuous 15-second phase.
        # Two spatially advected fields add shorter ripples without a clock reset.
        ripple = (
            self.e.sample(self.waterframes, 0.26 * t + 0.4).astype("f")
            - self.waterframes[0]
        )
        ripple = ripple.mean(2)
        ripple -= np.median(ripple)
        u, v = self.wx, self.wy
        value = cv.remap(
            ripple, u - 21, v + 10, cv.INTER_LINEAR, borderMode=cv.BORDER_REFLECT_101
        )
        noise = cv.remap(self.noise, u + 10 * t, v + 12 + 1.8 * t, cv.INTER_LINEAR)
        noise += 0.72 * cv.remap(
            self.noise, 510 - u - 7 * t, v + 44 - t, cv.INTER_LINEAR
        )
        change = np.clip(value * 0.63 + noise * (2.6 + force * 1.9), -19, 19)
        out[585:685, 255:620] = np.clip(
            self.water + (self.wm * change)[:, :, None] + 0.5, 0, 255
        )
        return np.rint(coverage * 255).astype("uint8")


class Empty:
    def draw(self, out, n):
        pass


def build():
    cv.setNumThreads(2)
    actor = Flock()
    frames = weather_v17.generate(Empty())
    first = next(frames)
    import wind as w

    weather = Weather(w.e)
    change = material(first)
    areas = []
    with ExitStack() as stack:
        writers = []
        for name in ["V22D", "V22E", "V22Mix"]:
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
                "4",
                "-preset",
                "fast",
                "-pix_fmt",
                "yuv420p",
            ]
            writers.append(
                stack.enter_context(
                    sp.Popen(cmd + [f"v22/{name}-plate.mp4"], stdin=sp.PIPE)
                )
            )
        for n in range(375):
            base = first if n == 0 else next(frames)
            if n == 0:
                print("Building 375 frames", flush=True)
            d = base.copy()
            areas.append(weather.update(d, n / 25, w.phase[n], w.wind(n / 25)))
            e = cv.add(base, change, dtype=cv.CV_8U)
            mix = cv.add(d, change, dtype=cv.CV_8U)
            for proc, im in zip(writers, [d, e, mix]):
                if n < 280:
                    actor.draw(im, n)
                proc.stdin.write(memoryview(im))
            if n in (0, 120, 250, 374):
                cv.imwrite(f"v22/plate-{n}.jpg", mix)
                print(n, flush=True)
        for p in writers:
            p.stdin.close()
            assert p.wait() == 0
    np.save("v22/coverage.npy", np.stack(areas))


if __name__ == "__main__":
    build()
