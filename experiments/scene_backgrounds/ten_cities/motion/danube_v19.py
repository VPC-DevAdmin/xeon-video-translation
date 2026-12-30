"""Budapest V19. Keep V18's registered Wan ferry, free its surrounding water."""

import cv2 as cv
import numpy as np

from cities import blur, ramp
from danube_v17 import gaussian
from danube_v18 import BudapestV18
from wan_ferry import PX_PER_FRAME

TESTS = {f"V19{k}": k for k in "ABCD"} | {"V19Mix": "ABCD"}
SETTINGS = {
    "A": {"replace_bow_fraction": 0.70},
    "B": {"foam_s": 5.1, "residual_s": 8.0},
    "C": {"ambient_displacement_native": 1.65},
    "D": {"contact_travel_native": 1.25},
}


def sample(f, x, y):
    return cv.remap(f, x, y, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)


class BudapestV19(BudapestV18):
    def __init__(self, key):
        super().__init__()
        self.changes = TESTS[key]

    def boat_water(self, light, wave, t):
        (n,) = super().boat_water(light, wave, t)
        # Wave is the travelling V17 field, sampled at fixed river locations.
        # Its phase is independent of the Wan take and of the ferry track.
        w = wave[:192]
        slope = np.tanh(cv.Sobel(w, cv.CV_32F, 0, 1, ksize=3) / 25)
        facet = np.tanh(cv.Sobel(w, cv.CV_32F, 1, 0, ksize=3) / 6)
        height = np.tanh(w / 11)
        if "C" in self.changes:
            x, y = self.x, self.y - 388
            # Two independent spatial scales travel downriver. Modulate the
            # actual reflection and the underlying image before surface().
            a = sample(self.slopes[0], x + self.speed * t + 310, y + 8)
            b = sample(self.slopes[1], x + self.speed * t * 0.83 + 75, y + 8)
            dx = np.tanh(0.6 * b + wave / 18)
            dy = np.tanh(0.8 * a + 0.33 * b)
            amount = SETTINGS["C"]["ambient_displacement_native"] * ramp(y, 105, 121)
            u, v = x + amount * dx, y + amount * dy
            static = self.strip
            moved = sample(static, u, v) - static
            shine = sample(light, x + amount * (dx + 2.4 * dy), v)
            light[:] = moved + shine * (1 + (0.46 * dy + 0.23 * dx)[..., None])
            wave[:] = sample(wave, u, v) + 5.5 * dy
        return n, slope, facet, height

    def draw_hull(self, frame, n, slope, facet, height):
        t = n / 24
        travel = n * PX_PER_FRAME
        # Include the full eight seconds of emitted water, even when the
        # stern and V18's local crop have already moved past it.
        lo = max(0, int(travel) - 300)
        hi = int(travel) + 436
        cut = np.s_[:192, lo:hi]
        x = self.x[cut]
        y = self.y[cut] - 388
        z = y - 114
        s = x - travel
        slope, facet, height = (f[:, lo:hi] for f in (slope, facet, height))
        dst = frame[388:580, lo:hi]
        free = dst.copy()
        # A hull blocks shore reflections. In the wash the specular return
        # is split by foam. Restore only the unscreened fraction of these
        # highlights when revealing the free river under the Wan crop.
        warm_bank = np.maximum(0, free[:, :, 0] - free[:, :, 2] + 8)
        screen = ramp(warm_bank, 4, 40) * (1 - ramp(y - 114, 19, 67))
        occlusion = ramp(s, -12, 40) * (1 - ramp(s, 337, 373))
        if "B" in self.changes:
            occlusion = np.maximum(
                occlusion, 0.70 * ramp(s, -171, -44) * (1 - ramp(s, 22, 45))
            )
        floor = np.float32([129, 136, 151])
        free -= np.maximum(free - floor, 0) * (screen * occlusion * 0.92)[..., None]
        super().draw_hull(frame, n)

        # Both images have already passed the inherited lens. Filter only
        # newly introduced corrections, never the already defocused cabin.
        def apply(mask, target):
            a = blur(mask, self.hull_sigma)[..., None]
            dst[:] += a * (target - dst)

        def refract(dx, dy):
            return sample(free, x - lo + dx, y + dy)

        aft = 38 - s
        bow = 355 - s
        side = ramp(s, 35, 55) * (1 - ramp(s, 273, 339))
        if "C" in self.changes:
            # Re-open the ambient river under the crop. Protect the generated
            # bow and wash so C remains an independent test.
            gap = ramp(s, 18, 61) * (1 - ramp(s, 265, 350))
            depth = ramp(z, 0, 9) * (1 - ramp(z, 41, 77))
            apply(depth * (0.54 * gap + 0.35 * ramp(z, 16, 35)), free)

        if "A" in self.changes:
            q = np.maximum(bow, 0)
            d = z - 1.5 - 0.20 * q - (1.1 + 0.035 * q) * height
            width = 2.1 + q * 0.033
            energy = ramp(bow, -10, 7) * (1 - ramp(bow, 22, 115))
            crest = energy * gaussian(d, width)
            trough = energy * gaussian(d - 5.6, width * 1.24)
            h = crest - trough
            field = refract(2.7 * h * facet, -2.3 * h)
            foam = crest * ramp(slope + 0.55 * facet, 0.42, 1.13)
            diff = 13 * h + 19 * crest * slope + 39 * foam - 8 * trough
            mask = (
                ramp(z, -1, 3)
                * ramp(bow, -19, -2)
                * (1 - ramp(bow, 80, 130))
                * (1 - ramp(z, 27, 49))
            )
            apply(
                SETTINGS["A"]["replace_bow_fraction"] * mask,
                field + blur(diff, self.hull_sigma)[..., None],
            )

        if "B" in self.changes:
            # V16 wash evaluates the surviving propeller packets at their
            # advected positions from the time they were emitted, including
            # pre-roll. The expanding pressure fronts outlive their foam.
            age = aft / (PX_PER_FRAME * 24 + self.flow)
            life = ramp(age, -0.25, 0.42) * (
                1 - ramp(age, 1.1, SETTINGS["B"]["residual_s"])
            )
            past = np.maximum(age, 0)
            r = z - 0.6 - 1.75 * height - 3.45 * past
            width = 1.8 + 0.55 * past
            front = life * (gaussian(r, width) - 0.85 * gaussian(r - 5.8, 1.2 * width))
            wash = self.wash(t, lo, x.shape)
            foam = sample(wash, x - lo + 4 * facet, y - 2.4 * height - slope)
            churn = (1 - np.exp(-0.9 * foam)) * (1 + 0.5 * slope)
            field = refract(
                2.5 * front + churn * facet * 2.7, -2.3 * front - 1.6 * churn * height
            )
            delta = (
                (32 + 17 * facet) * front
                + churn * 61
                + life * gaussian(r, 9) * slope * 20
            )
            wet = ramp(z, -6, 0) * (1 - ramp(z, 32, 55))
            mask = (
                wet
                * ramp(aft, -5, 11)
                * (1 - ramp(age, 6.0, SETTINGS["B"]["residual_s"]))
            )
            apply(mask, field + blur(delta, self.hull_sigma)[..., None])

        if "D" in self.changes:
            # Sample the currently visible cabin, including changes made by
            # Wan. Mirror it onto facets whose phase is tied to river space.
            d = np.maximum(0, z)
            sx = x - lo + (8 + 0.86 * d) * facet + 10 * slope
            sy = 110 - 1.54 * d + (4 + 0.6 * d) * slope + 3 * height
            source = sample(dst, sx, sy)
            strength = np.exp(-d / 21)
            reflection = (source - free) * 0.32
            warm = np.maximum(0, source[..., 0] - source[..., 2] - 7)
            reflection += warm[..., None] * np.float32([1.7, 0.72, 0.10])
            reflection += (14 + 17 * slope + 9 * height)[..., None]
            reflection *= (strength * (1 + 0.72 * facet))[..., None]
            lip = z + SETTINGS["D"]["contact_travel_native"] * slope
            contact = -19 * gaussian(lip + 1.4, 1.1) * (1 - 0.7 * height)
            field = refract(facet * 1.5, 1.3 * height)
            target = field + blur(reflection + contact[..., None], self.hull_sigma)
            apply(side * ramp(lip, -3.4, -0.4) * (1 - ramp(z, 26, 45)) * 0.83, target)
