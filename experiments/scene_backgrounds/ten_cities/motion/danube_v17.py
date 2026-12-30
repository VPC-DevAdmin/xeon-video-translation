"""Budapest V17. Displace the river and its reflected light with the ferry."""

import math

import cv2 as cv
import numpy as np

from cities import ramp
from danube_v15 import FERRY
from danube_v16 import BudapestV16

OPTICS = {"sigma_native": 2.52, "contrast": 0.89, "far_water_gain": 1.32}


def gaussian(x, width):
    return np.exp(-0.5 * (x / width) ** 2)


class BudapestV17(BudapestV16):
    def __init__(self, *, start_seconds=0.0):
        super().__init__(start_seconds=start_seconds)
        self.hull_sigma = OPTICS["sigma_native"]

    @staticmethod
    def heave(t):
        # Slowly varying phase, shared with the historical emission model.
        return 0.49 * math.sin(0.95 * t + 0.38 * math.sin(0.78 * t)) + 0.21 * math.cos(
            1.61 * t - 0.6
        )

    def current_ripples(self, t, wan_frame):
        waves = super().current_ripples(t, wan_frame)
        # Retain the actual V16 current. Carry coherent horizontal facets
        # through the far reach, including the gaps behind the rail.
        rows = np.s_[:200, :]
        reach = 1 - ramp(self.y[rows], 544, 587)
        x = self.x[rows] + self.speed[:200] * (t + self.start_seconds) + 32
        y = self.y[rows] - 380
        long = cv.remap(self.slopes[1], x, y, cv.INTER_LINEAR)
        short = cv.remap(self.slopes[0], x, y, cv.INTER_LINEAR)
        waves[rows] += reach * (
            (OPTICS["far_water_gain"] - 1) * waves[rows] + 4.4 * long + 2.7 * short
        )
        return waves

    def boat_water(self, light, wave, t):
        t += self.start_seconds
        # Refract the shore lights in river coordinates, even far away
        # from the vessel. Keep each light centred on its fixed source.
        y = self.y[:200] - 388
        x = self.x[:200]
        w = wave[:200]
        slope = np.tanh(cv.Sobel(w, cv.CV_32F, 0, 1, ksize=3) / 25)
        height = np.tanh(w / 11)
        side = np.tanh(cv.Sobel(w, cv.CV_32F, 1, 0, ksize=3) / 6)
        edge = ramp(y, 104, 126) * (1 - ramp(y, 160, 197))
        light[:200] = cv.remap(
            light[:200],
            x + edge * (7 * side + 3 * height),
            y + edge * 3 * slope,
            cv.INTER_LINEAR,
            borderMode=cv.BORDER_REPLICATE,
        )

        speed = FERRY["speed_native"]
        left = self.pos[0] + speed * t
        top = self.pos[1] + self.heave(t)
        angle = 0.091 * math.sin(0.96 * t - 1.36) + 0.038 * math.sin(1.74 * t + 0.61)
        lo, hi = max(0, int(left) - 232), min(int(left) + 400, w.shape[1])
        if lo >= hi:
            return (None,)
        region = np.s_[:, lo:hi]
        x, y = x[region], y[region]
        slope, height, side = slope[region], height[region], side[region]
        sea = w[region]
        shore = light[:200, lo:hi]
        local = x - lo
        s = x - left
        depth = y + 388 - top - 62 + math.radians(angle) * (s - 174)
        hull = ramp(s, 11, 21) * (1 - ramp(s, 318, 338))
        # The bow compresses the oncoming surface. A crest and a trailing
        # trough run out from the stem, widening in projected river depth.
        aft = 338 - s
        reach = np.maximum(0, aft)
        lead = ramp(aft, -13, 4) * (1 - ramp(aft, 24, 119))
        radius = 2.3 + 0.022 * reach
        offset = depth - 0.7 - 0.16 * reach - (1.2 + 0.017 * reach) * height
        front = lead * gaussian(offset, radius)
        hollow = lead * gaussian(offset - 2.05 * radius, 1.27 * radius)
        # Existing foam was emitted in world coordinates. Send expanding
        # crests out either side of that trail and fold them into the river.
        age = (17 - s) / (speed + self.flow)
        life = ramp(age, -0.2, 0.35) * (1 - ramp(age, 1.7, 5.1))
        dist = np.abs(depth - 0.8 - 1.9 * height)
        spread = dist - 4.65 * age
        diverge = life * gaussian(spread, 2.05 + 0.34 * np.maximum(age, 0))
        trough = life * gaussian(spread - 5, 2.65)
        foam = cv.remap(
            self.wash(t, lo, sea.shape),
            local + 4.5 * side,
            y - 2.4 * height - 0.75 * slope,
            cv.INTER_LINEAR,
        )
        churn = (1 - np.exp(-0.85 * foam)) * (1 + 0.40 * slope)
        # Displace both the actual river and what it reflects. This is done
        # before the common water lens, hull coverage and rail occlusion.
        face = hull * gaussian(depth - 4, 5.1)
        pressure = front - hollow + 0.75 * (diverge - trough) + 0.45 * face * slope
        dx = local + 6 * pressure + churn * 5 * side
        dy = y - 3.1 * pressure - 2 * churn * height
        shore[:] = cv.remap(
            shore, dx, dy, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE
        )
        sea[:] = cv.remap(sea, dx, dy, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
        z = depth + 1.4 - 1.35 * height - 0.6 * slope + 1.6 * front
        d = np.maximum(z, 0)
        shore *= (1 - hull * (1 - ramp(d, 5, 36)))[..., None]
        scatter = np.clip(0.8 * churn + 0.62 * diverge + 0.85 * front, 0, 1)
        shore *= (1 - 0.73 * scatter)[..., None]

        # A white hull redirects skylight. Sample the warm two-dimensional
        # cabin emission over a larger cone than the direct hull image.
        lit = self.illuminated(t)
        sx = s + (8 + 0.75 * d) * side + 8 * slope
        sy = 60 - d * 1.01 + (5 + 0.63 * d) * slope + 3 * height
        src = cv.GaussianBlur(lit, (0, 0), 9, sigmaY=3)
        mirror = cv.remap(src, sx, sy, cv.INTER_LINEAR)
        river = self.base[388:588, lo:hi] + shore + sea[..., None]
        weight = hull * ramp(z, -1, 3) * np.exp(-d / 26)
        shore += (mirror[..., :3] - river * mirror[..., 3:]) * (0.25 * weight)[
            ..., None
        ]
        emission = cv.GaussianBlur(self.cabin * lit[..., 0], (0, 0), 12, sigmaY=7)
        reflected = cv.remap(emission, sx, sy, cv.INTER_LINEAR)
        warm = weight * (3.85 + 1.85 * height + 1.3 * slope) * reflected
        shore += warm[..., None] * np.float32([1.62, 0.84, 0.15])
        shore += (
            weight * (19 + 16 * slope)
            + face * (6 + 14 * height)
            + front * (74 + 29 * slope + 21 * side)
            - hollow * 30
            + churn * 52
            + diverge * (35 + 24 * side)
            - trough * 21
        )[..., None]
        # Reduce contrast around the cabin's own mean, in premultiplied RGB.
        lit[..., :3] += (1 - OPTICS["contrast"]) * (lit[..., 3:] * 111 - lit[..., :3])
        return lit, left, top, angle, z, lo
