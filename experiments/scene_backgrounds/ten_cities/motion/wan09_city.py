"""Fixed 2x architecture reconstruction for the 08Mix Budapest scene."""

from pathlib import Path

import cv2 as cv
import numpy as np

from cities import W, blur, mix, poly, ramp
from wan06_city import Y
from wan07_city import bridge_depth
from wan08_city import Illumination08

TRIALS09 = {"A": "palace", "B": "bridge", "C": "hill", "Mix": "palace+bridge+hill"}
# Registered C03b crop boundaries in native plate pixels.
CROPS = {"palace": (0, 720, 408), "hill": (414, 816, 459), "bridge": (904, 768, 432)}
ASSETS = tuple("wan09_" + k + ".png" for k in CROPS)
ROWS = 388


def registered(key, native):
    left, w, h = CROPS[key]
    tile = cv.imread(str(Path(__file__).with_name(f"wan09_{key}.png")))
    if tile is None or tile.shape[1] < 2 * w or tile.shape[0] < 2 * h:
        raise ValueError(f"Missing or undersized reconstruction: {key}")
    tile = cv.resize(tile, (w * 2, h * 2), interpolation=cv.INTER_AREA)
    # A single smooth registration at plate build time, never per frame.
    target = native[:h, left : left + w]

    def guide(im):
        return blur(cv.cvtColor(im, cv.COLOR_BGR2GRAY), 1.3)

    flow = cv.calcOpticalFlowFarneback(
        guide(target),
        guide(cv.resize(tile, (w, h), interpolation=cv.INTER_AREA)),
        None,
        0.5,
        3,
        29,
        5,
        7,
        1.5,
        0,
    )
    flow = blur(np.clip(flow, -5, 5), 10)
    d = cv.resize(flow, (2 * w, 2 * h)) * 2
    y, x = np.indices((2 * h, 2 * w), dtype="f")
    aligned = cv.remap(
        tile,
        x + d[..., 0],
        y + d[..., 1],
        cv.INTER_CUBIC,
        borderMode=cv.BORDER_REFLECT_101,
    )
    return aligned[: 2 * ROWS, :, ::-1].astype("f")


def lens(src, sigma):
    # Integrate the lens in linear light at twice plate resolution before
    # area sampling. Keep extended illuminated stone distinct from lamps.
    r, _, b = cv.split(src)
    warm = ramp(r - b, 34, 92) * ramp(r, 157, 229)
    core = warm * ramp(r, 207, 254)
    rgb = (src / 255) ** 2.2
    point = core * (1 - 0.86 * ramp(blur(core, 10), 0.06, 0.38))
    rgb += point[..., None] * np.float32([1.95, 1.16, 0.38])
    focused = blur(rgb, 2 * sigma) + blur(point, 10)[..., None] * np.float32(
        [0.19, 0.095, 0.035]
    )
    return cv.resize(focused, (src.shape[1] // 2, ROWS), interpolation=cv.INTER_AREA)


def graded(src, base, sigma):
    radiance = lens(src, sigma)
    v = 255 * np.maximum(radiance, 0) ** (1 / 2.2)
    v = np.minimum(v, 221) + 31 * (1 - np.exp(-np.maximum(v - 221, 0) / 31))
    # Anchor exposure and white balance on the original broad illumination.
    # Hold emissive cores and retain the high-res texture of each material.
    warm = ramp(v[..., 0] - v[..., 2], 15, 70) * ramp(v @ Y, 103, 192)
    delta = blur(base, 12) - blur(v, 12)
    matched = v + delta * (0.94 - 0.66 * warm[..., None])
    return np.clip(matched, 0, 251)


def masks():
    y, x = np.mgrid[:ROWS, :W].astype("f")
    palace = poly(
        [
            (0, 96),
            (132, 96),
            (142, 132),
            (151, 131),
            (154, 57),
            (190, 7),
            (211, 7),
            (243, 65),
            (250, 139),
            (281, 141),
            (303, 95),
            (490, 94),
            (543, 139),
            (544, 210),
            (492, 226),
            (271, 232),
            (98, 243),
            (0, 248),
        ],
        4,
    )[:ROWS]
    bridge = bridge_depth()[:ROWS]
    # Include the vertical suspenders in the near opening and the dark
    # recess behind the keystone. Avoid discontinuities through the arch.
    arch = poly([(1490, 209), (1589, 210), (1594, 359), (1490, 359)], 3)[:ROWS]
    bridge = np.maximum(bridge, arch)
    # Keep the moving lanes and lamp occlusions on their original coordinates.
    deck = np.interp(
        x, [910, 1080, 1358, 1468, 1672], [418, 400, 380, 377, 376]
    ).astype("f")
    bridge *= ramp(x, 915, 956) * (1 - ramp(y - deck, -24, -15))
    return palace, bridge, 1 - ramp(y, 344, 387)


def compose(native, base, effects):
    palace, bridge, limit = masks()
    y, x = np.mgrid[:ROWS, :W].astype("f")
    light = ramp(base[..., 0] - base[..., 2], 12, 45) * ramp(base @ Y, 120, 187)
    sky = ramp(base[..., 2] - base[..., 0], 17, 36) * ramp(base @ Y, 131, 164)
    boundary = (1 - sky) * limit
    result = base.copy()
    layers = {}
    for k, (left, w, _) in CROPS.items():
        if k not in effects and "hill" not in effects:
            continue
        raw = registered(k, native)
        region = base[:, left : left + w]
        # The center tile has the four lit rooms. The tower and palace
        # are reconstructed from their own tiles even across the overlaps.
        if "hill" in effects:
            layer = graded(raw, region, 2.28)
            # Keep unlit trees quiet and retain the 08Mix practicals' falloff.
            tone = ramp(layer @ Y, 128, 208) * ramp(
                layer[..., 0] - layer[..., 2], 8, 37
            )
            layers[k] = mix(layer, region, 0.33 * tone)
        if k == "palace" and k in effects:
            p = graded(raw, region, 1.98)
            result[:, :w] = mix(region, p, 0.76 * palace[:, :w] * boundary[:, :w])
        if k == "bridge" and k in effects:
            near = graded(raw, region, 1.42)
            far = graded(raw, region, 1.92)
            b = mix(far, near, ramp(x[:, left:], 1060, 1440))
            result[:, left:] = mix(
                region, b, 0.86 * bridge[:, left:] * boundary[:, left:]
            )
    if "hill" in effects:
        hills = np.zeros_like(base)
        for k in ("palace", "hill", "bridge"):
            left, w, _ = CROPS[k]
            m = (
                ramp(x[:, left : left + w], left + 48, left + 248)
                if left
                else np.ones((ROWS, w), "f")
            )
            sl = hills[:, left : left + w]
            sl[:] = mix(sl, layers[k], m)
        # Exclude the structures being tested separately and protect small
        # foreground light sources on the lower bank.
        weight = (
            boundary
            * (1 - palace)
            * (1 - bridge)
            * (1 - 0.93 * ramp(y, 199, 248) * blur(light, 3))
        )
        result += 0.73 * weight[..., None] * (hills - base)
    return result.clip(0, 255)


class Reconstruction09(Illumination08):
    def __init__(self, key):
        super().__init__("Mix")
        base = self.base[:ROWS]
        base[:] = compose(cv.imread("C03b.png"), base, TRIALS09[key].split("+"))
