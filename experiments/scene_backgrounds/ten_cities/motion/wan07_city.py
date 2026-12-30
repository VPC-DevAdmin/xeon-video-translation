"""Budapest 07. Optical tests against the locked Wan 06Mix composition."""

from dataclasses import replace

import cv2 as cv
import numpy as np

from cities import H, W, blur, mix, poly, ramp
from danube_v14 import collar_correction
from korzo_v10 import foreground
from third import region
from wan06_city import Architecture, Y, outline, windows

OPTICAL_TESTS = {
    "A": "bridge",
    "B": "bloom",
    "C": "terraces",
    "D": "reflections",
    "Mix": "bridge+bloom+terraces+reflections",
}


def bridge_depth():
    # Follow the two suspension chains to their saddles, including the
    # foreground chain above the near portal. Keep openings on the hill plane.
    coverage = region("Budapest")
    chains = np.zeros_like(coverage)
    for points in (
        [(1150, 389), (1230, 379), (1292, 357), (1347, 321), (1415, 247)],
        [(1496, 197), (1548, 244), (1612, 286), (1671, 313)],
        [(1598, 195), (1630, 225), (1671, 260)],
    ):
        cv.polylines(chains, [np.int32(points)], False, 1, 19)
    crown = poly([(1385, 106), (1660, 107), (1641, 166), (1400, 177)], 5)
    return np.maximum.reduce((coverage, blur(chains, 4), crown))


def glow(w, h):
    # Reconstruct the additive term from the very same 8-bit optical input
    # as study.optics. Offset only its broad component before the shared
    # addition and tone curve. No clipping of negative intermediate values.
    source = cv.imread("Budapest-static.png")[:, :, ::-1].astype("f")
    r, _, b = cv.split(cv.resize(source, (w, h), interpolation=cv.INTER_CUBIC))
    emission = ramp(r - b, 18, 66) * ramp(r, 143, 225) * ramp(r, 191, 250)
    return emission, blur(emission, 13)[..., None] * np.float32([0.83, 0.4, 0.12])


def recession(base):
    # Partially undo the old broad veil at the waterfront. Preserve 06A's
    # canopy separation and the airlight on the most distant ridge.
    a = base[:408]
    y, x = np.mgrid[:408, :W].astype("f")
    roof = outline(
        x,
        [
            (0, 106),
            (118, 111),
            (150, 144),
            (260, 148),
            (294, 111),
            (488, 113),
            (541, 151),
            (697, 158),
            (910, 184),
            (1170, 222),
            (1410, 242),
        ],
    )
    dark = 1 - ramp(a @ Y, 118, 168)
    zone = ramp(y - roof, -2, 19) * (1 - bridge_depth()[:408]) * (1 - ramp(y, 348, 408))
    amount = (0.075 + 0.055 * ramp(y, 217, 340)) * zone * dark
    a[:] = np.clip(a + (a - np.float32([112, 124, 143])) * amount[..., None], 0, 255)


class Optics07(Architecture):
    def __init__(self, key):
        self.optical_tests = OPTICAL_TESTS[key].split("+")
        super().__init__("Mix")
        if "terraces" in self.optical_tests:
            recession(self.base)
        if "reflections" in self.optical_tests:
            # Rebuild premultiplied rear iron and its coverage together.
            # The track, kerb, front iron, and near-side collar repair stay fixed.
            self.optics = replace(self.optics, fence=1.39)
            self.fg = foreground(self.optics) + collar_correction(self.optics)
            self.spread *= 0.72
            self.fixed_lamps *= 1.13

    def lens(self, linear, original):
        h, w = linear.shape[:2]
        y, x = np.mgrid[:h, :w].astype("f")
        x *= W / w
        y *= H / h
        bridge = cv.resize(bridge_depth(), (w, h))
        if "bloom" in self.optical_tests:
            emission, halo = glow(w, h)
            # The study renderer adds extra radiance to every warm pixel.
            # Reduce that boost on the bridge before it spreads into stone.
            # Retain the original photographic exposure underneath.
            trim = 0.46 * emission * bridge * (1 - ramp(y, 368, 381))
            linear = linear - trim[..., None] * np.float32([4.6, 2.1, 0.72])
        focused, mask = super().lens(linear, original)
        source = windows(linear, x, y)
        if "terraces" in self.optical_tests:
            # Reduce the 06B detail recovery behind the cables, and
            # resolve the high ridge just enough to retain a roof boundary.
            hillside = (
                ramp(x, 762, 944)
                * (1 - ramp(x, 1378, 1420))
                * ramp(y, 168, 212)
                * (1 - ramp(y, 323, 363))
            )
            far = blur(source, self.optics.city)
            focused = mix(focused, far, 0.72 * hillside * (1 - bridge))
            ridge = (1 - ramp(y, 104, 143)) * ramp(x, 457, 538)
            focused = mix(focused, blur(source, 2.42), ridge * (1 - bridge))
        if "bridge" in self.optical_tests:
            # Two intermediate focus planes on the same source. Near stone
            # is at 70% of the city sigma, finer bulbs get a smaller core.
            u = ramp(x, 1025, 1450)
            local = mix(blur(source, 2.83), blur(source, 2.10), u)
            core = ramp(blur(ramp(source[..., 0], 0.58, 1.2), 3), 0.01, 0.30)
            local = mix(local, blur(source, 1.52), core * u * 0.80)
            focused = mix(focused, local, bridge * (1 - ramp(y, 378, 423)))
        if "bloom" in self.optical_tests:
            focused -= 0.48 * halo * (1 - ramp(y, 388, 430))[..., None]
        return focused, mask

    def surface(self, delta, sigma):
        # Same continuous current and lighting, before the fence occludes them.
        if "reflections" in self.optical_tests:
            sigma *= 0.81
        return super().surface(delta, sigma)
