"""Wan 05 steady practicals, relative atmospheric perspective and quay traffic."""

import numpy as np

from buda_v20 import POLES, Buda
from cities import W, blur, poly, ramp
from third import region


def depth_grade(base):
    """Native plate. Preserve the V13 trim and redistribute its broad airlight."""
    a = base[:466]
    y, x = np.mgrid[:466, :W].astype("f")
    bridge = region("Budapest")[:466]
    # Trace the ridge, the palace and the roofline of the river frontage.
    # A height ramp alone would put the castle dome on the sky plane.
    skyline = np.interp(
        x,
        [
            0,
            105,
            134,
            164,
            205,
            237,
            269,
            470,
            526,
            578,
            735,
            830,
            1090,
            1174,
            1210,
            1390,
            1445,
            1672,
        ],
        [108, 110, 144, 88, 34, 120, 118, 109, 68, 52, 46, 38, 52, 31, 52, 54, 79, 96],
    )
    sky = ramp(a[..., 2] - a[..., 0], 13, 32) * ramp(a.mean(2), 121, 161)
    occupied = (
        (1 - sky) * (1 - bridge) * ramp(y - skyline, -12, 10) * (1 - ramp(y, 437, 466))
    )
    palace = poly(
        [
            (0, 0),
            (241, 0),
            (486, 100),
            (548, 133),
            (538, 212),
            (516, 224),
            (265, 231),
            (0, 225),
        ],
        5,
    )[:466]
    ridge = (1 - palace) * (
        1
        - ramp(
            y,
            np.interp(x, [0, 510, 745, 1170, 1672], [125, 152, 142, 113, 126]),
            np.interp(x, [0, 510, 745, 1170, 1672], [145, 178, 165, 148, 158]),
        )
    )
    quay = ramp(
        y
        - np.interp(
            x,
            [0, 109, 235, 411, 487, 546, 609, 862, 1006, 1183, 1444, 1672],
            [319, 334, 327, 346, 318, 347, 330, 309, 223, 243, 246, 250],
        ),
        -8,
        12,
    )
    depth = (0.025 + 0.015 * palace + 0.026 * ridge) * (1 - quay) + 0.013 * quay
    # Remove some of the inherited flat veil from tree crowns to retain
    # dark occluding silhouettes in front of the receding masonry.
    tree = (1 - palace - ridge).clip(0, 1) * (1 - quay) * (1 - ramp(a.mean(2), 58, 92))
    strength = occupied * (
        1 - 0.94 * ramp(a[..., 0] - a[..., 2], 12, 48) * ramp(a[..., 0], 129, 190)
    )
    air = np.median(base[10:73, 275:475], axis=(0, 1))
    lin = (a.clip(0, 255) / 255) ** 2.2
    grey = lin @ np.float32([0.2126, 0.7152, 0.0722])
    # Extinction already reduces saturation and contrast. Only compensate
    # residual chroma, with no second contrast curve or animated focus.
    t = np.exp(-strength * (depth - 0.034 * tree))
    lin += (grey[..., None] - lin) * (0.31 * strength * depth)[..., None]
    out = lin * t[..., None] + (air / 255) ** 2.2 * (1 - t[..., None])
    a[:] = 255 * np.maximum(out, 0) ** (1 / 2.2)


class SteadyBuda(Buda):
    def __init__(self, version):
        super().__init__("V20Empty")
        assert version in ("E", "F", "G", "Mix") and len(self.light.points) > 0
        self.light.points.clear()
        self.car_lights = version == "G"
        if version != "E":
            depth_grade(self.base)

    def draw_hull(self, frame, n, *unused):
        # One southbound vehicle on the Buda quay behind the tram alignment.
        # Native piers and trunks occlude the light before the city lens.
        if not self.car_lights:
            return
        t = n / 24
        x0 = 615 - 44 * (t - 4.75)
        if x0 > 693 or x0 < 24:
            return
        y, x = np.mgrid[410:470, 0:700].astype("f")
        y0 = np.interp(x0, [0, 120, 305, 435, 585, 700], [444, 443, 439, 440, 437, 436])
        visible = 1 - ramp(y, 444 - 0.006 * x, 448 - 0.006 * x)
        for pole, width in POLES:
            if abs(pole - x0) < 30:
                visible *= ramp(abs(x - pole), width * 0.60, width + 1.2)
        for l, r in [
            (51, 82),
            (137, 168),
            (228, 242),
            (275, 297),
            (352, 376),
            (490, 518),
            (558, 571),
            (628, 690),
        ]:
            visible *= 1 - 0.94 * ramp(x, l - 2, l + 2) * (1 - ramp(x, r - 2, r + 2))
        dist = ((x - x0) / 4.9) ** 2 + ((y - y0) / 3.55) ** 2
        lamp = np.exp(-0.5 * dist) * ramp(x0, 28, 74) * (1 - ramp(x0, 631, 687))
        # This hook receives the already focused plate. Match its optics
        # on the occluded light contribution, including edges of the poles.
        exposed = blur(visible * lamp, self.optics.city)
        target = frame[410:470, :700]
        target += np.float32([86, 75, 60]) * exposed[..., None] * (1 - target / 290)
