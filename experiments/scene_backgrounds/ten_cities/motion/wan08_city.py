"""Wan 08. Resolve fixed architecture once on the registered 07Mix plate."""

import cv2 as cv
import numpy as np

from cities import H, W, blur, mix, ramp
from wan06_city import Y
from wan07_city import Optics07, bridge_depth, glow

TRIALS08 = {
    "A": "stone+wash",
    "B": "rooms",
    "C": "texture",
    "Mix": "stone+wash+rooms+texture",
}


def stone(x, y, emission, halo):
    # Native pier faces. Keep the cap lights, strings of bulbs, portal,
    # traffic and three lanterns separate from floodlit masonry.
    piers = np.zeros_like(x)
    for l, r in ((1405, 1504), (1572, 1636)):
        piers += ramp(x, l - 5, l + 4) * (1 - ramp(x, r - 6, r + 3))
    zone = piers * ramp(y, 232, 270) * (1 - ramp(y, 350, 365))
    for cx, cy in ((1425, 318), (1512, 328), (1644, 322)):
        zone *= ramp((x - cx) ** 2 + (y - cy) ** 2, 8**2, 15**2)
    # 07Mix has already removed 46% of the emission boost on the bridge.
    # Never subtract the underlying exposure, including at mask boundaries.
    bridge = cv.resize(bridge_depth(), (x.shape[1], x.shape[0]))
    trim = (1 - 0.46 * bridge) * zone * emission * 0.86
    return trim[..., None] * np.float32([4.6, 2.1, 0.72]), (0.42 * zone)[
        ..., None
    ] * halo


def wall_wash(linear, x, y, emission):
    # Re-light the stone below the suspension points. Spread the actual
    # uplight from the base of each pier. Use the unboosted surface as
    # reflectance so the portal, cables and lamp posts remain dark.
    material = np.maximum(
        linear - emission[..., None] * np.float32([4.6, 2.1, 0.72]), 0
    )
    stone = ramp(material @ Y, 0.045, 0.24)
    stone = 0.5 * stone + 0.5 * blur(stone, 2.6)
    piers = np.zeros_like(x)
    for left, right in ((1405, 1503), (1573, 1635)):
        piers += ramp(x, left - 3, left + 4) * (1 - ramp(x, right - 4, right + 2))
    # The ledge at the level of the lanterns shields the band below.
    wash = np.exp(-0.5 * ((y - 319) / 33) ** 2) * (1 - ramp(y, 320, 327))
    wash += 0.46 * np.exp(-0.5 * ((y - 343) / 11) ** 2) * ramp(y, 326, 334)
    response = piers * wash * stone * (1 - ramp(y, 350, 365))
    return response[..., None] * np.float32([1.01, 0.64, 0.33])


def palace(linear, x, y, emission):
    # Recover warm sources within the actual apertures before optical blur.
    # Suppress the broad wash over the stone between them. The four rooms
    # next to the presenter retain the individual 06C exposure trim.
    area = (1 - ramp(x, 529, 541)) * ramp(y, 106, 116) * (1 - ramp(y, 205, 221))
    room = (
        ramp(x, 547, 553)
        * (1 - ramp(x, 621, 628))
        * ramp(y, 105, 113)
        * (1 - ramp(y, 126, 134))
    )
    base = np.maximum(linear - emission[..., None] * np.float32([4.6, 2.1, 0.72]), 0)
    red, _, blue = cv.split(base)
    warm = ramp(red - blue, 0.075, 0.27) * ramp(red, 0.28, 0.64)
    # Vertical opening removes thin horizontal trim. Keep actual pane
    # widths and uneven brightness from C03b rather than fitting a grid.
    lit = cv.morphologyEx(warm, cv.MORPH_OPEN, np.ones((7, 3), "uint8"))
    core = np.minimum(warm, blur(lit, 0.75))
    strength = core * (1.48 + 3.10 * emission)
    # Preserve a softer, less emissive response on the dome drum.
    strength *= 1 - 0.47 * ramp(x, 149, 165) * (1 - ramp(x, 226, 242)) * (
        1 - ramp(y, 137, 149)
    )
    light = base + strength[..., None] * np.float32([1.40, 0.78, 0.28])
    return mix(linear, light, area), area, room


def settle(base):
    # Edge-aware smoothing confined to low-contrast variation on distant
    # surfaces. Work on the static plate, never on camera grain or motion.
    a = base[:445]
    y = np.arange(len(a), dtype="f")[:, None]
    l = a @ Y
    mean = blur(l, 4.1)
    var = np.maximum(blur(l * l, 4.1) - mean * mean, 0)
    bridge = bridge_depth()[: len(a)]
    light = ramp(a[..., 0] - a[..., 2], 4, 31) * ramp(l, 85, 146)
    weight = (1 - bridge) * (1 - ramp(y, 365, 441)) * (1 - ramp(l, 131, 162))
    weight *= 1 - ramp(blur(light, 3), 0.015, 0.31)
    # Guided low-pass on low variance regions with stronger smoothing of
    # leaf masses. Retain the edges of windows, eaves and the skyline.
    eps = 121 + 310 * (1 - ramp(mean, 51, 86))
    b = eps / (eps + var)
    low = blur(b * mean, 4.1) - blur(b, 4.1) * l
    a[:] += (weight * 0.52 * low)[..., None]
    chroma = a - (a @ Y)[..., None]
    a[:] += (blur(chroma, 4.2) - chroma) * weight[..., None] * 0.58


class Illumination08(Optics07):
    def __init__(self, key):
        self.treatments08 = TRIALS08[key].split("+")
        super().__init__("Mix")
        if "texture" in self.treatments08:
            settle(self.base)

    def lens(self, linear, original):
        if self.treatments08 == ["texture"]:
            return super().lens(linear, original)
        h, w = linear.shape[:2]
        y, x = np.mgrid[:h, :w].astype("f")
        x *= W / w
        y *= H / h
        emission, halo = glow(w, h)
        if "stone" in self.treatments08:
            loss, spill = stone(x, y, emission, halo)
            if "wash" in self.treatments08:
                linear = linear + wall_wash(linear, x, y, emission)
            linear = linear - loss
        if "rooms" in self.treatments08:
            linear, area, room = palace(linear, x, y, emission)
        focused, mask = super().lens(linear, original)
        if "stone" in self.treatments08:
            focused -= spill
        if "rooms" in self.treatments08:
            # A narrower core and the common halation give the windows
            # separation without changing the location of the facade.
            from wan06_city import windows

            detail = blur(windows(linear, x, y), 2.04)
            focused = mix(focused, detail, 0.74 * area + 0.93 * room)
            focused -= 0.29 * halo * area[..., None]
        return focused, mask
