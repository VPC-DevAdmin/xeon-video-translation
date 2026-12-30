"""Budapest architecture only. All masks live on the registered clean C03b plate."""

import cv2 as cv
import numpy as np

from cities import H, W, blur, mix, poly, ramp
from third import region
from wan05_city import SteadyBuda

TRIALS = {
    "A": "canopy",
    "B": "facades",
    "C": "windows",
    "Mix": "canopy+facades+windows",
}
Y = np.float32([0.2126, 0.7152, 0.0722])


def outline(x, pts):
    return np.interp(x, *zip(*pts, strict=True)).astype("f")


def canopy(base, raw):
    """Separate tree crowns and the terraces they obscure using source coverage."""
    rows = 380
    y, x = np.mgrid[:rows, :W].astype("f")
    lo = outline(
        x,
        [
            (0, 212),
            (130, 203),
            (251, 221),
            (424, 207),
            (523, 214),
            (642, 234),
            (780, 214),
            (916, 240),
            (982, 120),
            (1314, 117),
            (1410, 123),
        ],
    )
    hi = outline(
        x,
        [
            (0, 319),
            (88, 315),
            (166, 333),
            (252, 329),
            (285, 346),
            (399, 329),
            (489, 316),
            (551, 334),
            (641, 366),
            (874, 357),
            (951, 327),
            (983, 199),
            (1103, 193),
            (1200, 220),
            (1410, 228),
        ],
    )
    support = (
        ramp(y - lo, -12, 9) * (1 - ramp(y - hi, -6, 10)) * (1 - ramp(x, 1360, 1400))
    )
    support *= 1 - region("Budapest")[:rows]
    # Resolve silhouette coverage before the lens. Dark recesses of stone
    # buildings have similar RGB values, so constrain by hillside position.
    l = raw[:rows] @ Y
    leaves = blur((1 - ramp(l, 44, 86)) * support, 3.15)
    stone = blur(ramp(l, 69, 125) * support, 3.15)
    layer = base[:rows]
    level = layer @ Y
    weight = (1 - ramp(level, 104, 143)) * (
        1 - ramp(layer[..., 0] - layer[..., 2], 7, 28)
    )
    delta = weight * (10 * stone - 14 * leaves)
    layer[:] = np.clip(layer + delta[..., None] * np.float32([1.03, 1, 0.94]), 0, 255)


def facade_mask():
    # Weights track depth. Protect skyline edges, bridge piers and cables.
    castle = poly(
        [
            (0, 110),
            (107, 109),
            (134, 149),
            (154, 148),
            (163, 83),
            (200, 30),
            (237, 83),
            (241, 142),
            (291, 141),
            (309, 110),
            (493, 110),
            (541, 151),
            (714, 157),
            (736, 227),
            (511, 226),
            (0, 242),
        ],
        5,
    )
    mid = poly(
        [
            (739, 174),
            (924, 175),
            (946, 226),
            (983, 227),
            (1012, 201),
            (1153, 199),
            (1193, 230),
            (1398, 239),
            (1388, 348),
            (1010, 351),
            (935, 276),
            (743, 278),
        ],
        7,
    )
    front = poly(
        [
            (0, 311),
            (91, 317),
            (147, 350),
            (176, 326),
            (253, 328),
            (280, 355),
            (452, 344),
            (500, 318),
            (576, 346),
            (566, 412),
            (0, 412),
        ],
        6,
    )
    return np.maximum.reduce([castle * 0.68, mid * 0.85, front]) * (
        1 - region("Budapest")
    )


def windows(linear, x, y):
    # Radiance of the four existing rooms, before defocus and highlight roll-off.
    # Preserve different levels of interior light with a stationary response.
    pair = (
        ramp(y, 105, 112)
        * (1 - ramp(y, 127, 134))
        * ramp(x, 546, 552)
        * (1 - ramp(x, 624, 630))
    )
    trim = outline(
        x, [(551, 0.79), (560, 0.79), (580, 0.925), (597, 0.72), (617, 0.89)]
    )
    palace = ramp(y, 124, 144) * (1 - ramp(y, 209, 218)) * (1 - ramp(x, 525, 535))
    red = linear[..., 0]
    lit = ramp(red - linear[..., 2], 0.075, 0.38) * ramp(red, 0.19, 0.78)
    loss = lit * (pair * trim + 0.43 * palace)
    return linear - loss[..., None] * np.maximum(
        linear - np.float32([0.16, 0.13, 0.10]), 0
    )


class Architecture(SteadyBuda):
    def __init__(self, version):
        self.architecture_effects = TRIALS[version].split("+")
        super().__init__("Mix")
        if "canopy" in self.architecture_effects:
            # Buda.raw is a cropped quay patch after initialization.
            canopy(self.base, cv.imread("C03b.png")[:, :, ::-1].astype("f"))

    def lens(self, linear, original):
        h, w = linear.shape[:2]
        if "windows" in self.architecture_effects:
            y, x = np.mgrid[:h, :w].astype("f")
            linear = windows(linear, x * W / w, y * H / h)
        focused, mask = super().lens(linear, original)
        if "facades" in self.architecture_effects:
            # Two PSFs derived from the same optical input, no unsharp mask.
            # Keep the broad footprint of lamps across both apertures.
            weight = cv.resize(facade_mask(), (w, h), interpolation=cv.INTER_LINEAR)
            emit = ramp(linear[..., 0], 0.40, 0.95)
            light = blur(cv.dilate(emit, np.ones((11, 11), "uint8")), 3.0)
            weight *= 1 - ramp(light, 0.025, 0.53)
            focused = mix(focused, blur(linear, 1.75), weight)
        return focused, mask
