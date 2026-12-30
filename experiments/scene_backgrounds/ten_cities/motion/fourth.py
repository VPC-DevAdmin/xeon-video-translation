"""Registered water and facade pass for the three locked city cameras."""

import sys

import cv2 as cv
import numpy as np

from cities import NAMES, View, W, blur, build, mix, ramp
from revision import pedestrians
from third import Third, region


def sample(a, x, y):
    return cv.remap(
        a,
        x.astype("f"),
        y.astype("f"),
        cv.INTER_LINEAR,
        borderMode=cv.BORDER_REFLECT_101,
    )


def texture(rng, h, w, sx, sy):
    z = cv.GaussianBlur(rng.standard_normal((h, w)).astype("f"), (0, 0), sx, sigmaY=sy)
    return z / z.std()


def iron(x, y):
    """Subpixel profile on the source grid. Horizontal bars recede by 5 px."""
    z = y + (x - 437) * 0.0033
    a = np.maximum(8.1 - abs(z - 589.8), 7.7 - abs(z - 701.2))
    for center, offset in [(93, -1.6), (437, 0), (763, 1.2), (1114, 1.6), (1469, 1.8)]:
        t = y + offset
        half = np.interp(
            t,
            [
                524,
                526,
                530,
                536,
                543,
                552,
                559,
                562,
                567,
                572,
                576,
                582,
                596,
                602,
                605,
                610,
                675,
                682,
                687,
                692,
                711,
                714,
                720,
                726,
                740,
                751,
                753,
                761,
                763,
                781,
                786,
                790,
                799,
                802,
            ],
            [
                -3,
                5,
                10,
                15,
                17,
                16,
                10,
                10,
                17,
                21,
                35,
                36,
                36,
                32,
                21,
                16,
                16,
                19,
                23,
                38,
                37,
                23,
                21,
                16,
                18,
                24,
                26,
                32,
                31,
                31,
                37,
                39,
                40,
                44,
            ],
        ).astype("f")
        a = np.maximum(a, half - abs(x - center))
    return np.maximum(a, y - 798)


class Fourth(Third):
    # Linear sigma at 1080p. Keep fine detail in the closest window frames.
    facade = (4.9, 0.76, 12)

    def lens(self, linear, original):
        out = super().lens(linear, original)
        if self.name != "Trafalgar":
            return out
        h, w = out.shape[:2]
        protect = cv.resize(region(self.name), (w, h))
        return out, protect

    def register(self, clip):
        if self.name != "Trafalgar":
            return clip
        # Align the Wan spray tip vertically around the fixed nozzle. Sample
        # only the plume, never the background, bowl lip or outer curtains.
        y, x = np.mgrid[:310, :310].astype("f")
        aligned = []
        for src in clip:
            f = cv.resize(src, (310, 310), interpolation=cv.INTER_AREA)
            tip = np.flatnonzero((f[85:166, 76:104] > 138).sum(1) > 4)
            if not tip.size:
                raise ValueError("Fountain take lost the jet")
            dy = float(tip[0] + 399 - 433)
            match = (
                np.clip((185 - y) / 66, 0, 1)
                * ramp(y, 80, 101)
                * (1 - ramp(abs(x - 90), 19, 32))
            )
            aligned.append(sample(f, x, y + match * dy))
        return np.stack(aligned)

    def __init__(self, name, dry=False):
        super().__init__(name, dry)
        rng = np.random.default_rng(427)
        if self.street:
            self.flow = texture(rng, 500, 1600, 1.7, 3.2)
            self.splash = texture(rng, 512, 512, 3.9, 0.85)
            return
        if self.buda:
            self.danube()
        else:
            self.current = texture(rng, 770, W + 220, 7.2, 1.7)
            self.fine = texture(rng, 840, W + 240, 3.1, 1.0)

    def square(self, frame, t, f):
        View.square(self, frame, t, None)
        y, x = np.mgrid[410:595, :452].astype("f")
        jet = (
            (1 - ramp(abs(x - 90), 13, 22))
            * ramp(y, 426, 434)
            * (1 - ramp(y, 490, 499))
        )
        # Travel time under gravity. Texture is injected at the bowl lip,
        # accelerates to the lower basin and widens slightly as it drops.
        drop = np.maximum(y - 503, 0)
        age = (np.sqrt(16**2 + 2 * 340 * drop) - 16) / 340
        dx = (x - 88) / (1 + 0.145 * age / 0.56)
        curtain = (
            ramp(abs(dx), 29, 58)
            * (1 - ramp(abs(dx), 68, 77))
            * ramp(y, 503, 510)
            * (1 - ramp(y, 558, 567))
        )
        flow = sample(self.flow, dx + 165, 90 + 82 * (t - age))
        # Diagonal fragments travel down the curtain. No traveling sine bands.
        delta = curtain * flow * 8.5
        if f is not None:
            residual = f[96:281, :]
            bounded = 29 * np.tanh(residual / 29)
            delta[:, :310] += bounded * (0.86 * jet + 0.57 * curtain)[:, :310]
        # Ripples extend across the exposed pool but stay below the sculpture.
        lip = (
            ramp(y, 559, 565)
            * (1 - ramp(y, 566, 570))
            * (1 - ramp(abs(x - 88), 76, 95))
        )
        pool = (
            ramp(y, 565, 571)
            * (1 - ramp(y, 581, 585))
            * ramp(x, 207, 216)
            * (1 - ramp(x, 425, 442))
        )
        pool *= 1 - ramp(x, 298, 317) * (1 - ramp(x, 366, 382))
        splash = sample(
            self.splash, x + 14 * np.cos(0.015 * y) + 3 * t, y - 350 - 12 * t
        )
        delta += splash * (11 * lip + 5 * pool)
        frame[410:595, :452] += blur(delta, 1.54)[..., None]
        pedestrians(frame, t, False)
        self.light.apply(frame, t)

    def danube(self):
        # Recover a continuous water layer under iron before displacing it.
        # The original prevented motion in rectangular strips even above posts.
        x, y = self.x, self.y
        src = cv.imread("Budapest-static.png")[388:806, :, ::-1].astype("f")
        profile = iron(x, y)
        a = ramp(profile, -1.5, 1.5)
        # Refine mouldings from observed luminance only close to the outline.
        edge = 1 - ramp(abs(profile), 0.5, 4)
        edge *= 1 - ramp(y, 793, 798)
        a += edge * ((1 - ramp(src[:, :, 1], 61, 111)) - a)
        a = blur(a, 0.91)
        # Use normalized convolutions, filling through the iron with intact
        # water from both sides. No foreground texture enters the flow lookup.
        clear = 1 - ramp(profile, -5, -3)
        rgb = src * np.float32([0.954, 0.994, 1.035])

        def resolve(s):
            denom = blur(clear, s)
            return blur(rgb * clear[..., None], s) / np.maximum(denom, 1e-5)[
                ..., None
            ], denom

        water, confidence = resolve(3.03)
        broad, _ = resolve(13)
        water = mix(broad, water, ramp(confidence, 0.025, 0.55))
        # Keep the lit bridge and its foot outside the replacement area.
        start = 504 + 32 * ramp(x, 1310, 1342)
        blend = ramp(y, start, start + 15)
        upright = blur(rgb, 0.98)
        self.strip = mix(self.strip, water, blend)
        self.base[388:806] = mix(self.strip, upright, a)
        self.visibility = 1 - a
        self.m = ramp(y, 491, 499) * (1 - ramp(y, 799, 805))
        self.m *= 1 - ramp(x, 1334, 1346) * (1 - ramp(y, 530, 539))
        self.m *= 1 - ramp(x, 921, 933) * (1 - ramp(x, 1128, 1140)) * (
            1 - ramp(y, 489, 497)
        )
        self.tone = np.clip((water[:, :, 0] - water[:, :, 2] + 15) / 56, 0, 1)

    def surface(self, delta, sigma):
        # Occlude the finished moving layer once, including the wake.
        change = super().surface(delta, sigma)
        return change * self.visibility[..., None] if self.buda else change

    def river(self, frame, n, t, wan_frame):
        if self.buda:
            return super().river(frame, n, t, wan_frame)
        x, y = self.x, self.y
        d = y - self.weir
        # In this plate the foam lies on the near side of the diagonal crest.
        # A streamline coordinate gives a slow approach, faster spill and
        # spreading outflow. Advect two non-repeating scales of surface relief.
        distance, transit = self.stream()
        s = np.interp(d, distance, transit).astype("f")
        u = sample(self.current, x + 45 + 0.047 * d, 295 + s * 5 - 5 * t)
        v = sample(self.fine, x + 92 + 0.047 * d, 332 + s * 6.1 - 6.1 * t)
        wave = 0.73 * u + 0.30 * v
        crest = ramp(d, -5, 1) * (1 - ramp(d, 14, 24))
        warp = wave * (1.0 - 0.62 * crest)
        moved = sample(self.strip, x - 0.24 * warp, y - 388 + 0.9 * warp)
        # No global light modulation. Wan contributes only inside the spill.
        ripples = (2.95 * u + 1.48 * v) * (1 + 0.66 * crest)
        if wan_frame is not None:
            p = sample(wan_frame, x * 896 / 832, self.v)
            ripples += 0.85 * crest * p
        self.navigation(frame, t, moved - self.strip, ripples, wave, u, v)

    @staticmethod
    def stream():
        d = np.arange(-160, 395, dtype="f")
        speed = np.interp(
            d, [-160, -28, -6, 0, 9, 16, 35, 95, 395], [3, 3, 6, 19, 42, 26, 8, 6, 9]
        )
        return d, np.cumsum(1 / speed)

    def launch_water(self, movement, flicker, wave, u, v, along, dist, scale):
        # Shed water is carried away from the stern as the launch advances.
        stern = along - 87 * scale
        age = stern.clip(0, 230) / 35.5
        wake_y = dist - 2.5 * age - wave
        fade = ramp(stern, -8, 9) * np.exp(-age / 3) * (1 - ramp(stern, 165, 223))
        width = 2.6 + age * 1.6
        wake = fade * np.exp(-((wake_y / width) ** 2))
        wake += 0.5 * fade * np.exp(-(((wake_y - age * 2.2) / 3.1) ** 2))
        bow = along + 93 * scale
        spray = (
            ramp(bow, -13, 1)
            * (1 - ramp(bow, 10, 115))
            * np.exp(-(((dist - 0.076 * bow - wave) / 3.2) ** 2))
        )
        hull = (
            ramp(bow, -10, 9)
            * (1 - ramp(stern, -12, 17))
            * ramp(dist, -3, 2)
            * (1 - ramp(dist + wave, 3, 17))
        )
        clear = 1 - ramp(self.y - self.weir, -12, 0)
        foam = clear * (wake * (23 + 3 * u) + spray * (42 + 4 * v))
        contact = (hull * clear)[..., None] * (
            np.float32([-12, -18, -23]) + wave[..., None] * 3
        )
        return movement + (flicker + foam)[..., None] + contact


if __name__ == "__main__":
    for city in sys.argv[1:]:
        if city in NAMES:
            build(city, "--proof" in sys.argv, factory=Fourth)
