"""Budapest V15. One moving hull, its reflection and a current-relative wake."""

import math

import cv2 as cv
import numpy as np

from cities import blur, ramp
from danube_v14 import BudapestV14

FERRY = {
    "speed_native": 25.7,
    "mirror": 0.25,
    "wake_seconds": 5.1,
    "heave_period": 6.8,
    "pitch_degrees": 0.034,
}


class BudapestV15(BudapestV14):
    def __init__(self, *, start_seconds=0.0):
        super().__init__()
        # The river takes have a local shot clock. A subsequent segment can
        # advance the ferry independently and let the wake leave the frame.
        if start_seconds < 0:
            raise ValueError("Ferry time must be nonnegative")
        self.start_seconds = start_seconds
        x = np.arange(self.sprite.shape[1], dtype="f")[None, :]
        self.cabin = np.zeros_like(self.sprite[..., 0])
        r, _, b, a = self.sprite[36:52].transpose(2, 0, 1)
        self.cabin[36:52] = ramp(r - b, 15, 63) * ramp(r, 75, 164) * a
        self.panes = 0.5 + 0.5 * np.tanh(4 * np.sin((x - 5) * 0.121))

    @staticmethod
    def heave(t):
        # ~0.25 px maximum excursion in the 1080p output.
        return 0.176 * np.sin(
            t * (2 * math.pi / FERRY["heave_period"])
        ) + 0.04 * np.sin(0.72 * t + 0.6)

    def illuminated(self, t):
        rgb = self.sprite.copy()
        blend = self.panes
        change = blend * np.sin(0.74 * t + 0.3) + (1 - blend) * np.sin(1.03 * t + 2.0)
        rgb[..., :3] += (change * self.cabin)[..., None] * np.float32([9, 6, 2])
        return rgb

    def boat_water(self, light, wave, t):
        t += self.start_seconds
        speed = FERRY["speed_native"]
        left = self.pos[0] + speed * t
        top = self.pos[1] + float(self.heave(t))
        angle = FERRY["pitch_degrees"] * (
            0.64 * math.sin(0.86 * t - 1) + 0.36 * math.sin(1.25 * t)
        )
        # Confine sampling to the path and the dispersing trail.
        x0, x1 = max(0, int(left) - 202), min(wave.shape[1], int(left) + 380)
        if x0 >= x1:
            return (None,)
        area = np.s_[:218, x0:x1]
        s = self.x[area] - left
        y = self.y[area]
        ripples = wave[area]
        crest = np.tanh(ripples / 6)
        level = top + 62 - math.radians(angle) * (s - 174)
        depth = y - level
        z = depth - 0.85 * crest
        d = np.maximum(z, 0)
        hull = ramp(s, 10, 23) * (1 - ramp(s, 319, 338))
        field = light[area]
        # Occlude bank reflections and project the same lit premultiplied
        # cabin back into the water. Perturb rays more at longer distances.
        field *= (1 - hull * (1 - ramp(z, 9, 49)))[..., None]
        lit = self.illuminated(t)
        sx = s + crest * (1.2 + 0.27 * d)
        sy = 62 - d * 1.13 + crest * (1.4 + 0.47 * d)
        mirror = cv.remap(lit, sx, sy, cv.INTER_LINEAR)
        river = self.base[388:606, x0:x1] + field + ripples[..., None]
        weight = hull * ramp(z, -1, 3) * np.exp(-d / 31)
        field += (mirror[..., :3] - river * mirror[..., 3:]) * (
            FERRY["mirror"] * weight
        )[..., None]
        # Short, cool white hull return and longer streaks from lit panes.
        windows = cv.remap(self.windows, sx, np.zeros_like(sx), cv.INTER_LINEAR)
        power = cv.remap(lit[..., 0], sx, sy, cv.INTER_LINEAR)
        band = (
            weight
            * windows
            * ramp(d, 1, 7)
            * (0.75 + 0.44 * crest + 0.28 * ramp(power, 100, 187))
        )
        field += band[..., None] * np.float32([91, 46, 4])
        contact = hull * ramp(z, -4, 0) * np.exp(-d / 4.6)
        field += (weight * np.exp(-d / 16) * (40 + 12 * crest) - contact * 64)[
            ..., None
        ]

        # The foam separates into two shoulders that widen and dissipate.
        # Advect the wash at the velocity of the water, opposite the hull.
        aft = 17 - s
        age = np.maximum(aft, 0) / (speed + self.speed[:218])
        trail = ramp(aft, -11, 7) * (1 - ramp(age, 0.94, FERRY["wake_seconds"]))
        dz = y - (self.pos[1] + 63 + self.heave(t - age) + 1.2 * crest)
        broken = np.tanh((ripples - cv.GaussianBlur(ripples, (0, 0), 15, sigmaY=4)) / 4)
        width = 1.75 + 0.38 * age
        near = np.exp(-0.5 * ((dz - 2.6 * age) / width) ** 2)
        far = np.exp(-0.5 * ((dz + 1.55 * age) / width) ** 2)
        wash = np.exp(-0.5 * ((dz - 0.55 * age) / (2 + age)) ** 2)
        trough = np.exp(-0.5 * ((dz - 2.6 * age - 2 * width) / width) ** 2)
        foam = (
            near * (52 + 24 * broken)
            + far * (27 - 14 * broken)
            + wash * (14 + 8 * crest)
            - trough * 19
        )
        # A short curved pressure ridge runs aft from the stem.
        back = 337 - s
        ridge = z - 0.35 - 0.16 * np.maximum(back, 0)
        wedge = ramp(back, -6, 3) * (1 - ramp(back, 6, 49))
        bow = wedge * (62 + 11 * broken) * np.exp(-0.5 * (ridge / 1.92) ** 2)
        # Turbulence scatters the strong quay-light streak at the stern.
        scatter = (
            trail * np.maximum(wash, near) + wedge * np.exp(-0.5 * (ridge / 3) ** 2)
        ).clip(0, 1)
        field *= (1 - 0.68 * scatter)[..., None]
        field += (trail * foam + bow)[..., None]
        return lit, left, top, angle, z, x0

    def draw_hull(self, frame, lit, left=0, top=0, angle=0, z=None, x0=0):
        if lit is None:
            return
        # One subpixel transform of the source. Only the bottom edge meets
        # the crests. Keep coordinates valid as the bow exits the frame.
        x, y = int(left) - 16, int(top) - 16
        w, h = min(lit.shape[1] + 32, frame.shape[1] - x), lit.shape[0] + 32
        if w <= 0:
            return
        matrix = cv.getRotationMatrix2D((174, 62), angle, 1)
        matrix[:, 2] += [left - x, top - y]
        hull = cv.warpAffine(lit, matrix, (w, h))
        line = z[y - 388 : y - 388 + h, x - x0 : x - x0 + w]
        hull *= (1 - ramp(line, -1.3, 1.0))[..., None]
        hull = blur(hull, self.hull_sigma)
        dst = frame[y : y + h, x : x + w]
        dst[:] = dst * (1 - hull[..., 3:]) + hull[..., :3]
