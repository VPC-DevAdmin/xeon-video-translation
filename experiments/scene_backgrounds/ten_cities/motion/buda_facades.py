"""Wan 04 C/D. Registered architecture only, before shared lens and occlusion."""

import math

import numpy as np

from cities import ramp

STRENGTH = {"NearTram-B-wan04C": 0.62, "NearTram-B-wan04D": 1.0}

# Timing in seconds and centres in the unprojected output plate. The light
# changes once in each room, retaining the original illumination elsewhere.
ROOMS = [
    (3.85, 0.56, [(355, 176), (376, 176), (396, 176)], 62),
    (5.72, 0.49, [(1450, 109), (1470, 109)], 57),
    (7.35, 0.52, [(642, 136), (665, 136)], -0.47),
    (9.20, 0.67, [(1581, 104)], 56),
    (11.05, 0.54, [(196, 218), (210, 218)], 53),
    (13.24, 0.66, [(1164, 134), (1183, 134)], 49),
]
# Partial obscuration passes across a small group, never the entire building.
SHADOWS = [
    (1.53, 0.42, 586, 218, 34, 0.38),
    (3.35, 0.37, 224, 145, -49, 0.47),
    (4.91, 0.51, 1251, 109, 14, 0.51),
    (5.8, 0.44, 310, 221, 58, 0.51),
    (7.85, 0.52, 464, 212, -62, 0.54),
    (8.48, 0.40, 1098, 134, -14, 0.57),
    (9.93, 0.44, 79, 174, 16, 0.53),
    (10.72, 0.48, 1459, 109, -30, 0.58),
    (12.11, 0.38, 696, 255, -20, 0.57),
    (12.60, 0.68, 234, 146, 68, 0.41),
    (14.37, 0.55, 545, 215, 63, 0.54),
]


def facade(plate, n, gain):
    t = n / 24
    # The distant ridge is continuous behind the speaker. Keep the foreground
    # bridge and its cable, wires, water, road and sky out of the treatment.
    src = plate[:340].astype("f")
    y, x = np.ogrid[:340, :1920]
    lower = np.interp(
        x,
        [0, 730, 1040, 1110, 1320, 1480, 1560, 1610, 1660, 1920],
        [333, 320, 300, 238, 235, 227, 239, 130, 129, 118],
    )
    mask = (1 - ramp(y, lower - 50, lower)) * ramp(y, 28, 60)
    mask *= 1 - ramp(src[:, :, 2] - src[:, :, 0], 19, 33) * ramp(src[:, :, 2], 143, 180)
    mask = mask.astype("f")
    # A shallow, aperiodic variation of airlight and local contrast. Offset
    # the large soft regions in time and space. Never move or refocus edges.
    veil = np.zeros_like(mask)
    for mid, width, cx, sx, amp in [
        (1.36, 1.17, 390, 333, -0.043),
        (4.85, 1.69, 90, 281, 0.079),
        (5.67, 1.26, 569, 219, 0.043),
        (7.44, 1.60, 1450, 430, -0.042),
        (8.64, 1.21, 229, 302, -0.052),
        (10.56, 1.49, 1300, 345, 0.076),
        (12.23, 1.38, 540, 337, 0.077),
        (14.68, 1.02, 125, 205, -0.043),
    ]:
        veil += np.float32(
            amp
            * math.exp(-0.5 * ((t - mid) / width) ** 2)
            * np.exp(-0.5 * ((x - cx - 46 * (t - mid)) / sx) ** 2)
        )
    diff = veil[..., None] * (np.float32([145, 157, 175]) - src)
    # Independently timed warm pools. The multiplier acts only on the
    # existing luminous part of a facade, retaining relief and dark masonry.
    for j, (cx, cy, rx, ry) in enumerate(
        [
            (49, 203, 95, 65),
            (221, 167, 58, 71),
            (341, 199, 90, 53),
            (508, 201, 99, 54),
            (660, 131, 74, 46),
            (1185, 125, 98, 41),
            (1490, 106, 108, 41),
        ]
    ):
        change = 0.083 * math.sin((1.08 + 0.071 * j) * t + 2.9 * j) + 0.049 * math.sin(
            2.24 * t + j * 1.74
        )
        sl = np.s_[
            max(0, cy - 2 * ry) : min(cy + 2 * ry, 340),
            max(0, cx - 2 * rx) : cx + 2 * rx,
        ]
        a = src[sl]
        yy, xx = np.ogrid[sl]
        d = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2
        pool = (1 - ramp(d, 0, 4)) * ramp(a[:, :, 0] - a[:, :, 2], 0, 28) * change
        diff[sl] += pool[..., None] * np.maximum(a - np.float32([80, 82, 88]), 0)
    for at, duration, coords, amount in ROOMS:
        f = ramp(t, at, at + duration)
        if not f:
            continue
        for cx, cy in coords:
            sl = np.s_[cy - 29 : cy + 30, cx - 25 : cx + 26]
            yy, xx = np.ogrid[-29:30, -25:26]
            a = src[sl]
            if amount < 0:
                core = (1 - ramp(abs(xx), 6, 14)) * (1 - ramp(abs(yy), 7, 21))
                color = np.maximum(a - np.float32([103, 103, 109]), 0)
            else:
                r2 = (xx / 6.4) ** 2 + (yy / 8) ** 2
                core = 0.89 * np.exp(-0.5 * r2) + 0.11 * np.exp(-0.14 * r2)
                color = np.float32([1.19, 0.89, 0.36]) * (1 - ramp(a, 157, 248))
            diff[sl] += f * amount * core[..., None] * color
    for mid, span, cx, cy, travel, amount in SHADOWS:
        q = (t - mid) / span
        if abs(q) > 1.6:
            continue
        c = cx + travel * q * 0.56
        sl = np.s_[cy - 32 : cy + 33, max(0, int(c) - 35) : int(c) + 36]
        yy, xx = np.ogrid[sl]
        cover = (1 - ramp(abs(q), 0.28, 1.6)) * np.exp(
            -0.5 * (((xx - c) / 9.7) ** 2 + ((yy - cy) / 14) ** 2)
        )
        diff[sl] -= (
            amount
            * cover[..., None]
            * np.maximum(src[sl] - np.float32([103, 104, 109]), 0)
        )
    out = plate.copy()
    out[:340] = (
        np.rint(src + gain * diff * mask[..., None]).clip(0, 255).astype("uint8")
    )
    return out
