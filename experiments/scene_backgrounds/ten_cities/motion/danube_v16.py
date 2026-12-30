"""Waterline test. The vessel follows V15, while foam lives in river coordinates."""

import math

import cv2 as cv
import numpy as np

from cities import ramp
from danube_v15 import FERRY, BudapestV15

WATER = {"foam_lifetime": 5.1, "fps": 24, "reflection_decay": 22.0, "seed": 1603}


class BudapestV16(BudapestV15):
    def __init__(self, *, start_seconds=0.0):
        super().__init__(start_seconds=start_seconds)
        # A persistent slope field for the exposed reach. The same samples
        # disturb river brightness, mirrored rays, the wet edge and foam.
        rng = np.random.default_rng(WATER["seed"])
        self.slopes = []
        for length, height in ((9.5, 1.6), (19, 2.4)):
            texture = rng.standard_normal((216, 4096)).astype("f")
            texture = cv.GaussianBlur(texture, (0, 0), length, sigmaY=height)
            self.slopes.append(texture / texture.std())
        # Stable emission intensities, including a pre-roll for the first frame.
        self.emissions = rng.uniform(0.45, 1.40, (2600, 3)).astype("f")
        self.flow = float(self.speed[self.pos[1] + 62 - 388, 0])

    def wash(self, t, x0, shape):
        # Re-evaluate all surviving emissions from absolute birth timestamps.
        # This stays deterministic with random seeks and across shot splits.
        fps = WATER["fps"]
        life = WATER["foam_lifetime"]
        field = np.zeros(shape, "f")
        now = math.floor(t * fps)
        for k in range(now - math.ceil(life * fps), now + 1):
            birth = k / fps
            age = t - birth
            if age >= life or age <= 0:
                continue
            fade = min(1, age / 0.18) * (1 - age / life) ** 1.35
            # Vary the rate at emission, never with present vessel position.
            j = k + 160
            launch = (
                1 + 0.43 * math.sin(3.69 * birth) + 0.22 * math.cos(8.19 * birth + 0.5)
            )
            origin = self.pos[0] + 17 + FERRY["speed_native"] * birth
            u = origin - self.flow * age - x0
            v = self.pos[1] + 63 - 388 + self.heave(birth)
            if u < -42 or u >= shape[1] + 42:
                continue
            for side, (spread, strength) in enumerate(
                ((2.65, 1.0), (-1.7, 0.63), (0.3, 0.52))
            ):
                energy = self.emissions[j, side]
                cx = u + (energy - 1) * (5 + age)
                cy = (
                    v
                    + age * spread * (0.7 + 0.35 * energy)
                    + 1.4 * math.sin(birth * 5 + side)
                )
                sx, sy = 3.0 + 1.55 * age, 1.05 + 0.48 * age
                lo, hi = max(0, int(cx - 3 * sx)), min(shape[1], int(cx + 3 * sx) + 1)
                if hi <= lo:
                    continue
                rows = slice(int(cy - 3 * sy), int(cy + 3 * sy) + 1)
                gx = np.exp(-0.5 * ((np.arange(lo, hi) - cx) / sx) ** 2)
                gy = np.exp(-0.5 * ((np.arange(rows.start, rows.stop) - cy) / sy) ** 2)
                field[rows, lo:hi] += np.outer(gy, gx) * (
                    energy * launch * fade * strength / sx
                )
        return field

    def boat_water(self, light, wave, t):
        t += self.start_seconds
        left = self.pos[0] + FERRY["speed_native"] * t
        top = self.pos[1] + float(self.heave(t))
        angle = FERRY["pitch_degrees"] * (
            0.64 * math.sin(0.86 * t - 1) + 0.36 * math.sin(1.25 * t)
        )
        x0, x1 = max(0, int(left) - 230), min(wave.shape[1], int(left) + 393)
        if x0 >= x1:
            return (None,)
        area = np.s_[:200, x0:x1]
        x, y = self.x[area], self.y[area]
        s = x - left
        depth = y - (top + 62 - math.radians(angle) * (s - 174))
        hull = ramp(s, 9, 24) * (1 - ramp(s, 317, 339))
        # V15's open river remains untouched outside the disturbed reach.
        w = wave[area]
        along = x + self.speed[:200] * t + 32
        across = y - 380
        a, b = [cv.remap(tex, along, across, cv.INTER_LINEAR) for tex in self.slopes]
        height = np.tanh(w / 7.5 + 0.6 * a)
        slope = np.tanh(cv.Sobel(w, cv.CV_32F, 0, 1, ksize=3) / 17 + 0.63 * b)
        lateral = np.tanh(cv.Sobel(w, cv.CV_32F, 1, 0, ksize=3) / 2.8 + 0.75 * a)
        foam = self.wash(t, x0, w.shape)
        foam = cv.remap(foam, x - x0, y - 388 - 1.6 * height, cv.INTER_LINEAR)
        wash = (1 - np.exp(-0.82 * foam)) * (1 + 0.35 * slope)
        # Submerge the dark baked fringe in the crests. The body and window
        # image above it are identical to V15, including the cabin lights.
        z = depth + 1.55 - 1.4 * height - 0.55 * slope
        d = np.maximum(z, 0)
        field = light[area]
        field *= (1 - hull * (1 - ramp(z, 7, 42)))[..., None]
        lit = self.illuminated(t)
        # A cone of reflected rays samples a 2D radiance image. Preserve
        # the broad source location, lose the regular window spacing.
        sx = s + (7 + 0.72 * d) * lateral + 6 * slope
        sy = 60 - 1.11 * d + (6 + 0.95 * d) * slope + 5 * height
        source = cv.GaussianBlur(lit, (0, 0), 12, sigmaY=3)
        mirror = cv.remap(source, sx, sy, cv.INTER_LINEAR)
        emit = cv.GaussianBlur(self.cabin * lit[..., 0], (0, 0), 16, sigmaY=5)
        glints = cv.remap(emit, sx, sy, cv.INTER_LINEAR)
        return_light = hull * ramp(z, -1, 3) * np.exp(-d / WATER["reflection_decay"])
        river = self.base[388:588, x0:x1] + field + w[..., None]
        field += (mirror[..., :3] - river * mirror[..., 3:]) * (
            FERRY["mirror"] * return_light
        )[..., None]
        field += (glints * return_light * (1.91 + 1.18 * height))[
            ..., None
        ] * np.float32([1.6, 0.87, 0.20])
        # Smooth, irregular pressure waves. No dark stroke along the hull.
        aft = 337 - s
        bow = ramp(aft, -10, 2) * (1 - ramp(aft, 6, 55))
        ridge = np.exp(-0.5 * ((z - 1.4 - 0.17 * np.maximum(aft, 0)) / 2.35) ** 2)
        side = hull * np.exp(-0.5 * ((z - 4 - 1.8 * slope) / 3.2) ** 2)
        field *= (1 - 0.67 * np.clip(wash + bow * ridge, 0, 1))[..., None]
        field += (
            wash * 76
            + bow * ridge * (57 + 19 * slope)
            + side * (11 + 14 * height)
            + return_light * (6 + 10 * slope)
        )[..., None]
        return lit, left, top, angle, z, x0
