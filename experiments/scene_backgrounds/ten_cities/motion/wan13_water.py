"""Wan 13. Rebuild the river before foreground, tram and camera exposure."""

import subprocess as sp
from pathlib import Path

import cv2 as cv
import numpy as np

from cities import ramp
from danube_v14 import collar_correction
from korzo_v10 import LENSES, foreground
from wan12_water import BAND, blur, mean_plate, source, transmission

TRIALS13 = {
    "A": "broadband",
    "B": "perspective",
    "C": "short wave motion",
    "D": "projected lamps",
    "E": "reflected colour",
    "Mix": "complete",
}
REFERENCE = "a7dde2b0f78c4d87fc986938fb51d4a632b4455dd923502a8880a1aa14e57f32"
HEIGHT, WIDTH = 200, 1920


def lerp(a, b, t):
    return a + (b - a) * t


def lookup(field, x, y):
    return cv.remap(
        field,
        x.astype("f"),
        y.astype("f"),
        cv.INTER_LINEAR,
        borderMode=cv.BORDER_REPLICATE,
    )


class Band:
    """One scale of stochastic waves. All horizontal rows share one material clock."""

    def __init__(self, x, y, scale, sigma, interval, seed):
        self.x = x + 56
        self.speed = 4 + 6 * (scale - 1 / 3)
        self.interval = interval
        self.seed = seed
        self.sigma = sigma
        self.cache = {}
        # Inverse projected distance is linear across scan lines. Integrate
        # vertical sample density. Horizontal footprints shrink separately,
        # avoiding a radial fan of diagonal crests at the edge of the shot.
        self.y = np.broadcast_to(np.cumsum(scale**-1.43, axis=0) + 8, y.shape).copy()
        self.scale = scale
        self.shape = (int(self.y.max()) + 16, WIDTH + 112)

    def packet(self, k):
        rng = np.random.default_rng([self.seed, k + 4])
        z = rng.standard_normal(self.shape, dtype="f")
        # White input has a continuous spectrum of directions. Band-limit its
        # slope in the viewing direction first, before projection to pixels.
        z = cv.GaussianBlur(z, (1, 0), self.sigma)
        z = cv.Sobel(z, cv.CV_32F, 0, 1, ksize=1)
        z = lookup(z, self.x, self.y)
        out = np.zeros_like(z)
        for r in (1 / 3, 2 / 3, 1):
            weight = np.maximum(0, 1 - 3 * abs(self.scale - r))
            if not weight.any():
                continue
            wide = cv.GaussianBlur(z, (0, 1), self.sigma * 5.8 * r)
            out += wide * weight * np.sqrt(r)
        return out / max(out.std(), 1e-6)

    def at(self, t):
        # Normalized cubic interpolation of independent packets. Every packet
        # has its own local time origin. No restart, tiling or frame noise.
        s = t / self.interval
        j = int(s)
        a = s - j
        weights = np.array(
            [
                (1 - a) ** 3,
                4 - 6 * a * a + 3 * a**3,
                1 + 3 * a + 3 * a * a - 3 * a**3,
                a**3,
            ],
            "f",
        )
        weights /= np.linalg.norm(weights)
        self.cache = {k: v for k, v in self.cache.items() if k >= j - 1}
        out = 0
        for k, w in zip(range(j - 1, j + 3), weights, strict=True):
            if k not in self.cache:
                self.cache[k] = self.packet(k)
            # Shift by fractional pixels at constant downstream velocity.
            u = (s - k) * self.interval * self.speed
            i = np.floor(u).astype("i")
            row = np.arange(HEIGHT)[:, None]
            ix = np.arange(WIDTH)[None, :] + i
            b = self.cache[k]
            out += w * lerp(
                b[row, ix.clip(0, WIDTH - 1)],
                b[row, (ix + 1).clip(0, WIDTH - 1)],
                u - i,
            )
        return out.astype("f")


def open_mean(mean, alpha):
    # Only use clear water samples. Fill hidden spans for the diagnostic
    # from the same temporal mean. Never reflect ironwork or tram lights.
    m = ramp(alpha, 0.965, 0.999)

    def fill(sx, sy):
        den = blur(m, sx, sy)
        return blur(m[..., None] * mean, sx, sy) / np.maximum(den[..., None], 1e-5), den

    coarse, _ = fill(55, 33)
    medium, w = fill(14, 13)
    fine, v = fill(3, 2)
    base = lerp(coarse, medium, ramp(w, 0.035, 0.32)[..., None])
    return lerp(base, fine, ramp(v, 0.05, 0.72)[..., None])


def projections(bank, x, y):
    # View-specific pixel calibration. Quay and bridge are at different
    # ranges. Mirror each about its own projected shoreline in a level camera.
    line = np.interp(x, [0, 990, 1300, 1920], [562, 560, 557, 557]).astype("f")
    foot = np.interp(x, [0, 1000, 1200, 1600, 1920], [561, 561, 568, 603, 628]).astype(
        "f"
    )
    row = y + 544
    yy, xx = np.indices(bank.shape[:2], dtype="f")
    deck = np.interp(
        xx, [1020, 1150, 1410, 1630, 1920], [484, 456, 438, 430, 427]
    ).astype("f")
    span = (
        ramp(xx, 1000, 1070) * ramp(yy - deck, -115, -74) * (1 - ramp(yy - deck, 5, 37))
    )
    # Include the masonry separately from point-like lamp sources.
    tower = ramp(xx, 1542, 1580) * (1 - ramp(xx, 1890, 1920))
    segment = np.maximum(span, tower * ramp(yy, 240, 335) * (1 - ramp(yy, 490, 514)))
    red, green, blue = cv.split(bank)
    lit = ramp(red - blue, 20, 69) * ramp(red, 133, 222) * ramp(green, 92, 192)
    lit *= ramp(yy, 292, 334) * (1 - ramp(yy, 510, 535))
    energy = lit * (0.40 + 1.1 * ramp(red, 185, 247))

    # Reflect and stretch each source at its x position. Use two widths
    # to retain direction inside the softer, longer path.
    def project(src, h):
        a = blur(src, 5.1, 24)
        b = blur(src, 9.4, 54)
        return lookup(0.63 * a + 0.37 * b, x, 2 * h - row)

    quay = project(energy * (1 - segment), line)
    lamps = project(energy * segment, foot)
    paths = 1 - np.exp(-4.2 * (quay + 0.82 * lamps))
    # Unlit projected architecture, mixed with diffuse cool surface return.
    diffuse = np.minimum(bank, np.float32([154, 154, 163]))
    colour = lookup(blur(diffuse, 16, 24), x, 2 * line - row)
    near = lookup(blur(diffuse, 12, 25), x, 2 * foot - row)
    colour = lerp(colour, near, ramp(x, 1050, 1675)[..., None])
    return colour, paths


class River13:
    rail = 0.62

    def __init__(self, key, parent, diagnostics=True):
        assert key in TRIALS13
        self.key = key
        self.alpha = transmission()
        self.mean = mean_plate(parent)
        self.base = open_mean(self.mean, self.alpha)
        self.y, self.x = np.indices(self.alpha.shape, dtype="f")
        self.z = ramp(self.y, 9, 187)
        self.depth = np.clip((self.y[:, :1] - 15) / 160, 0, 1)
        self.scale = (
            (1 + 2 * self.depth) / 3 if key != "A" else np.full_like(self.depth, 0.83)
        )
        self.fast = key not in ("A", "B")
        self.rebuild = key in ("D", "E", "Mix")
        self.colour = key in ("E", "Mix")
        self.mix = key == "Mix"
        self.bands = [
            Band(
                self.x,
                self.y,
                self.scale,
                sigma,
                step if self.fast else step * 2.5,
                seed,
            )
            for sigma, step, seed in [
                (3.2, 0.55, 1301),
                (1.65, 0.255, 1302),
                (0.94, 0.145, 1303),
            ]
        ]
        self.reader = source(parent)
        ok, f = self.reader.read()
        assert ok
        self.reader.release()
        self.reader = source(parent)
        self.j, self.checked, self.last = 0, 0, -1
        self.trace = []
        # The plate contains the actual dusk architecture before the tram.
        self.mirror, self.paths = projections(
            f[:554, :, ::-1].astype("f"), self.x, self.y
        )
        self.warm = ramp(self.base[..., 0] - self.base[..., 2], -7, 57)
        # Use the actual premultiplied foreground, including the dusk grade.
        # Sampling old water at the iron edges would retain the old lamp halos.
        op = LENSES["V11C"]
        fg = cv.resize(
            foreground(op) + collar_correction(op),
            (1920, 1080),
            interpolation=cv.INTER_CUBIC,
        )[BAND]
        self.front = fg[..., :3] * np.float32([0.878, 0.909, 0.93])
        self.trans = (1 - fg[..., 3:]).clip(0, 1)
        self.shore = (self.alpha[..., None] / np.maximum(self.trans, 0.001)).clip(0, 1)
        # Clear the inherited reflection at the bank transition with a
        # neighbouring dry masonry sample, outside the water support.
        dry = lookup(self.mean, self.x, np.maximum(self.y - 7, 0))
        self.under = lerp(
            self.mean, dry, ramp(self.shore, 0, 0.35) * ramp(self.trans, 0.74, 1)
        )
        # The old quay mask bisects a baked lamp at the left cutwater.
        # Extend the surface to the visible stone edge, retaining the post
        # in front of it. Reconstruct just the contaminated side of the
        # transition from adjacent stone at the same height.
        corner = (
            ramp(self.x, 1522, 1535)
            * (1 - ramp(self.x, 1559, 1566))
            * ramp(self.y, 6, 13)
            * (1 - ramp(self.y, 36, 44))
        )[..., None]
        edge = 1 - ramp(self.x + 0.23 * (self.y - 21), 1543, 1556)
        extended = np.maximum(
            self.shore, edge[..., None] * ramp(self.y, 9, 19)[..., None]
        )
        self.shore = lerp(self.shore, extended, corner)
        self.alpha = np.maximum(self.alpha, (corner * self.trans)[..., 0])
        stone = lookup(
            self.mean, np.maximum(self.x, 1558 + (self.x - 1558) * 0.15), self.y
        )
        self.under = lerp(self.under, stone, corner * ramp(self.trans, 0.7, 1))
        self.writer = None
        if diagnostics:
            self.writer = sp.Popen(
                [
                    "ffmpeg",
                    "-nostdin",
                    "-v",
                    "error",
                    "-y",
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "rgb24",
                    "-s",
                    "1920x200",
                    "-r",
                    "24",
                    "-i",
                    "-",
                    "-an",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "veryfast",
                    "-threads",
                    "2",
                    "-pix_fmt",
                    "yuv420p",
                    "-crf",
                    "11",
                    "-movflags",
                    "+faststart",
                    "Open.mp4",
                ],
                stdin=sp.PIPE,
            )

    def water(self, t):
        a, b, c = [layer.at(t) for layer in self.bands]
        slope = 0.62 * a + 0.68 * b + 0.39 * c
        # Variance at the far end is lost to the same optical footprint.
        scatter = 0.42 * a + 0.79 * b + 0.56 * c
        sky = np.float32([0.9, 1, 1.09])
        if not self.rebuild:
            ambient = self.base
            weight = self.warm
        else:
            if self.colour:
                ambient = 0.55 * self.mirror + np.float32([48, 56, 65])
                if self.mix:
                    ambient = lerp(ambient, np.float32([104, 115, 129]), 0.22)
            else:
                ambient = np.float32([122, 131, 144]) + 0.16 * (self.mirror - 94)
            # A fixed source path fragmented by the local water slopes.
            shift = (6 + 7 * self.z) * np.tanh(0.86 * b + 0.47 * c)
            weight = lookup(self.paths, self.x + shift, self.y + 6 * np.tanh(slope))
            if self.mix:
                # Bring out the dim tails still visible above the rail.
                weight = 1 - (1 - weight) ** 1.75
            ambient = ambient + weight[..., None] * np.float32([79, 45, 9])
        # A soft tail on illuminated facets rather than independent sparks.
        edge = np.tanh(0.94 * slope + 0.42 * b)
        sparkle = np.maximum(0, np.tanh(c * 0.96 + b * 0.43) - 0.38) ** 2
        energy = 22 * edge + (33 if self.fast else 0) * (sparkle - 0.071)
        if self.mix:
            energy = 32 * edge + 54 * (sparkle - 0.071)
        diffuse = scatter * (12.4 - 1.8 * self.z)
        new = (
            ambient
            + diffuse[..., None] * sky
            + (weight * energy)[..., None] * np.float32([1.18, 0.91, 0.51])
        )
        return blur(new, 1.88, 1.88)

    def draw(self, n):
        assert n == self.last + 1
        self.last = n
        while int((self.j + 0.5) * 24 / 25) < n:
            assert self.reader.grab()
            self.j += 1
        ok, a = self.reader.read()
        assert ok and int((self.j + 0.5) * 24 / 25) == n
        self.j += 1
        frame = a[:, :, ::-1].copy()
        roi = frame[BAND]
        field = self.water(n / 24)
        assert np.isfinite(field).all()
        if self.writer:
            self.writer.stdin.write(
                field.round().clip(0, 255).astype("uint8").tobytes()
            )
        out = lerp(self.under, self.front + self.trans * field, self.shore)
        out = lerp(roi, out, ramp(self.alpha[..., None], 0, 0.045))
        roi[:] = np.clip(np.rint(out), 0, 255)
        assert not np.any(cv.absdiff(roi, a[BAND, :, ::-1])[self.alpha == 0])
        self.checked += 1
        self.trace.append([n, field.mean(), field.std(), field.min(), field.max()])
        if n == 359:
            self.reader.release()
            if self.writer:
                self.writer.stdin.close()
                assert self.writer.wait() == 0
            np.savetxt(
                Path("river.csv"),
                self.trace,
                delimiter=",",
                header="frame,mean,sd,min,max",
            )
        return frame
