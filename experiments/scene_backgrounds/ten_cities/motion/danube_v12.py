"""Budapest V11C background-only experiments on the native 1672 pixel plate."""

import math

import cv2 as cv
import numpy as np

from cities import W, blur, ramp
from korzo_v10 import BudapestPlate
from third import region

TRIALS = {"V12A": "A", "V12B": "B", "V12C": "C", "V12Mix": "ABC"}


def atmosphere(base):
    # Use the registered image-space bridge mask, preserving its open portals.
    image = base[:492]
    y, x = np.mgrid[: len(image), :W].astype("f")
    bridge = region("Budapest")[: len(image)]
    # Approximate sky silhouette. Limit the transition to masonry/foliage.
    roof = np.interp(
        x[0],
        [
            0,
            96,
            142,
            166,
            197,
            231,
            242,
            298,
            486,
            553,
            617,
            1010,
            1176,
            1220,
            1390,
            1500,
            1672,
        ],
        [108, 108, 147, 58, 22, 61, 146, 109, 109, 63, 46, 54, 34, 55, 52, 72, 99],
    )
    land = ramp(y, roof - 8, roof + 10)
    blue = ramp(image[..., 2] - image[..., 0], 13, 42) * ramp(image[..., 1], 110, 151)
    city = land * (1 - blue) * (1 - ramp(y, 280, 464))
    strength = (1 - bridge) * city * (0.12 - 0.04 * ramp(y, 120, 340))
    strength += bridge * (0.06 - 0.03 * ramp(x, 1040, 1495))
    strength *= 1 - ramp(y, 436, 488)
    # Keep point emitters luminous, avoid introducing a new blur pass.
    luma = image @ np.float32([0.2126, 0.7152, 0.0722])
    strength *= 1 - ramp(luma, 165, 221)
    avg = cv.resize(
        blur(cv.resize(image, (418, 123), interpolation=cv.INTER_AREA), 8),
        (W, len(image)),
        interpolation=cv.INTER_CUBIC,
    )
    shade = (1 - ramp(luma, 48, 145)) * city * (1 - bridge)
    image += strength[..., None] * (avg - image) + shade[..., None] * np.float32(
        [3, 4, 5]
    )


class Evening:
    def __init__(self, original, vary):
        self.original = original
        self.extra = []
        self.windows = []
        if not vary:
            return
        # Retain the original steady floodlights. Add only to existing small
        # warm windows and scattered quay fixtures, excluding the deck.
        for i, j, m, phase, hz in original.points:
            x, y = i + 16, j + 16
            if (x > 895 and y < 220) or (x > 860 and y > 300) or y > 395:
                continue
            if m.max() < 0.20:
                continue
            spill = blur(m, 5.0)
            spill[[0, -1]] = 0
            spill[:, [0, -1]] = 0
            self.extra.append((i, j, 0.23 * m + 0.07 * spill, phase, hz))
        # A few existing windows go dim or brighten over independent intervals.
        for cx, cy, start, end, amount in [
            (559, 119, 2.8, 4.5, -32),
            (616, 118, 9.8, 11.4, -21),
            (386, 153, 6.1, 7.8, 15),
        ]:
            i, j, m, *_ = min(
                original.points,
                key=lambda p: (p[0] + 16 - cx) ** 2 + (p[1] + 16 - cy) ** 2,
            )
            assert abs(i + 16 - cx) < 3 and abs(j + 16 - cy) < 3
            self.windows.append((i, j, m, start, end, amount))

    def apply(self, img, t):
        self.original.apply(img, t)
        for i, j, m, p, hz in self.extra:
            u = hz * t + p
            gain = (
                6.4 * math.sin(u)
                + 3.4 * math.sin(2.32 * u + p)
                + 1.6 * math.sin(4.13 * u + 1.41)
            )
            img[j : j + 33, i : i + 33] += gain * m
        for i, j, m, start, end, amount in self.windows:
            img[j : j + 33, i : i + 33] += m * (amount * ramp(t, start, end))


def moving_deck(frame, t):
    # Original lane projection and tower occlusions, with irregular headways.
    lane = frame[309:454, 820:]
    y, x = np.mgrid[309:454, 820:W].astype("f")
    screen = np.ones_like(x)
    for l, r in ((976, 1020), (1084, 1114), (1400, 1477), (1594, 1649)):
        screen *= 1 - ramp(x, l - 5, l + 5) * (1 - ramp(x, r - 5, r + 5))
    for lane_id, seeds in enumerate(
        (
            (0, 71, 119, 259, 300, 423, 496, 591, 733, 802),
            (34, 92, 202, 251, 394, 506, 551, 612, 728, 900),
        )
    ):
        direction = 1 - 2 * lane_id
        for k, seed in enumerate(seeds):
            phase = 1.97 * k + lane_id
            event = 1 + (k * 4.31 + 2 * lane_id) % 13
            delay = 0.006 * math.tanh((t - event) / 0.71)
            u = (
                seed / 930
                + direction * (t * 0.061 + 0.003 * math.sin(t * 0.75 + phase) - delay)
            ) % 1
            px = 841 + 861 * u / (1.69 - 0.69 * u)
            py = (
                423
                - 0.083 * (px - 841)
                + 1.65 * math.sin((px - 841) * math.pi / 790)
                - 5 * lane_id
            )
            gain = ramp(px, 864, 918) * (1 - ramp(px, 1645, 1670))
            if not gain:
                continue
            a, b = max(0, int(px) - 820 - 42), min(W - 820, int(px) - 820 + 43)
            sx, sy = x[:, a:b] - px, y[:, a:b] - py
            r = 4.7 + 2.95 * u
            color = np.float32([1, 0.25, 0.12] if lane_id else [1, 0.87, 0.68])
            brake = math.exp(-0.5 * ((t - event + 0.18) / 0.34) ** 2) if lane_id else 0
            power = (
                (73 if lane_id else 97)
                * gain
                * (0.93 + 0.10 * math.sin(0.79 * t + phase))
                * (1 + 0.36 * brake)
            )
            # Soft silhouette interrupts only the light behind the lane.
            body = np.exp(-0.5 * ((sx / (1.6 * r)) ** 2 + ((sy + 2) / (0.62 * r)) ** 2))
            dst = lane[:, a:b]
            reveal = screen[:, a:b, None]
            dst -= np.maximum(dst - 62, 0) * (0.31 * gain * body[..., None]) * reveal
            pair = 0
            for off in (-1, 1):
                d = ((sx + off * (1.6 + 2 * u)) ** 2 + sy**2) / r**2
                pair += 0.41 * (1 - ramp(d, 0.26, 2.3)) + 0.125 * np.exp(-d * 0.17)
            dst += pair[..., None] * power * color * (1 - dst / 285) * reveal


class BudapestV12(BudapestPlate):
    def __init__(self, key):
        super().__init__("V11C")
        self.effects = TRIALS[key]
        if "B" in self.effects:
            atmosphere(self.base)
        if "C" in self.effects:
            self.deck = moving_deck
            self.paths = []
            self.fixed_lamps = self.lamps.copy()
            # Pair existing reflection maxima to luminous source pixels at
            # the same azimuth. Drive both before boat occlusion and focus.
            line = self.lamps[111]
            peaks = (
                np.where(
                    (line[1:-1] > 0.1)
                    & (line[1:-1] >= line[:-2])
                    & (line[1:-1] > line[2:])
                )[0]
                + 1
            )
            for peak in peaks:
                lo, hi = int(peak) - 16, int(peak) + 17
                top = 419 if peak > 850 else 383
                area = self.base[top:454, lo:hi]
                score = (area[..., 0] - area[..., 2]) * ramp(area[..., 0], 136, 206)
                j, i = np.unravel_index(score.argmax(), score.shape)
                if score[j, i] < 26:
                    continue
                cx, cy = lo + int(i), top + int(j)
                yy, xx = np.mgrid[-16:17, -16:17].astype("f")
                bulb = np.exp(-(xx * xx + yy * yy) / 59)[..., None] * np.float32(
                    [13, 9, 5]
                )
                sl = slice(peak - 42, peak + 43)
                path = np.exp(-0.5 * ((self.x[:, sl] - peak) / 15) ** 2)
                self.paths.append((cx, cy, sl, path, bulb))
            assert self.paths, "No corresponding light sources"
            print("Linked lamps", [(x, y) for x, y, *_ in self.paths], flush=True)
        self.light = Evening(self.light, "A" in self.effects)

    def river(self, frame, n, t, wan_frame):
        if "C" in self.effects:
            self.lamps[:] = self.fixed_lamps
            for x, y, sl, path, bulb in self.paths:
                wave = 0.72 * math.sin(1.53 * t + 0.04 * x) + 0.28 * math.sin(
                    2.19 * t + 0.23 * x
                )
                frame[y - 16 : y + 17, x - 16 : x + 17] += wave * bulb
                self.lamps[:, sl] *= 1 + 0.13 * wave * path
        super().river(frame, n, t, wan_frame)
