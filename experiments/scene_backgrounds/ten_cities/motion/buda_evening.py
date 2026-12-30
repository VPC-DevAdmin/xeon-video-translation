"""Small lighting events on the Buda bank, in registered V20 plate coordinates.

No oscillating exposure, sky change or procedural grain. The light receivers
are on the far side of the river. Composite the near tram and presenter later.
"""

import math

import numpy as np

from cities import ramp

TRIALS = {"NearTram-B-wan04A": "V20Empty", "NearTram-B-wan04B": "V20Tram"}

# A few rooms on different levels. Timing describes a one-way change in
# occupancy. Model the defocused window aperture with a soft core and skirt.
ROOMS = (
    (4.35, 0.43, 70, [(51, 402), (72, 402), (91, 402)], 7, 8),
    (6.72, 0.54, -0.58, [(653, 135)], 12, 10),
    (8.68, 0.42, 74, [(357, 177), (377, 177), (397, 177)], 7, 7),
    (11.42, 0.48, -0.32, [(380, 394)], 10, 9),
    (13.14, 0.53, 65, [(194, 220), (208, 220)], 6, 12),
)
# Apparent brightness changes of small distant sources are independent.
# Suppress a light briefly as something passes between it and the camera.
SHADE = (
    (3.75, 0.47, 244, 144, 16, 11, 0.30),
    (5.56, 0.63, 322, 225, 25, 15, 0.39),
    (6.12, 0.46, 456, 395, 14, 10, 0.52),
    (7.84, 0.39, 522, 393, 14, 11, 0.42),
    (9.8, 0.58, 79, 175, 9, 9, 0.43),
    (10.65, 0.77, 481, 218, 28, 15, 0.36),
    (12.3, 0.54, 615, 303, 13, 11, 0.46),
    (14.44, 0.62, 320, 396, 11, 10, 0.40),
)
# V20 plate lamp, receiving reflection x and time of passing obstruction.
QUAY = ((347, 464, 298, 7.16), (505, 459, 505, 11.8))


def patch(dst, source, cx, cy, sx, sy, amount, mode):
    x0, x1 = max(0, int(cx - 4 * sx)), min(dst.shape[1], int(cx + 4 * sx) + 1)
    y0, y1 = max(0, int(cy - 4 * sy)), min(dst.shape[0], int(cy + 4 * sy) + 1)
    y, x = np.ogrid[y0:y1, x0:x1]
    r2 = ((x - cx) / sx) ** 2 + ((y - cy) / sy) ** 2
    mask = (0.89 * np.exp(-0.5 * r2) + 0.11 * np.exp(-0.15 * r2)).astype("f")
    a = source[y0:y1, x0:x1].astype("f")
    if mode == "room":
        # The input bank is already defocused. Roll off bright windows.
        delta = amount * np.float32([1.22, 0.86, 0.31]) * (1 - ramp(a, 140, 255))
    elif mode == "shade":
        # A common attenuation across each lamp core preserves its profile.
        if cx == 653:
            mask = (
                (1 - ramp(abs(x - cx), 20, 31)) * (1 - ramp(abs(y - cy), 11, 22))
            ).astype("f")
        else:
            mask = (1 - ramp(r2, 0.55, 5.8)).astype("f")
        delta = amount * np.maximum(a - np.float32([96, 98, 107]), 0)
    else:
        # Let only the warm component of existing light change. Architecture,
        # cold water and foreground metal keep their exposure.
        energy = ramp(a[..., 0] - a[..., 2], 2, 20) * ramp(a[..., 0], 70, 110)
        mask = (1 - ramp(r2, 0.35, 6.5)).astype("f")
        if mode == "water":
            energy *= ramp(y, 556, 567) * (1 - ramp(y, 585, 598))
        delta = amount * energy[..., None] * np.maximum(0, a - np.float32([70, 76, 87]))
    dst[y0:y1, x0:x1] += mask[..., None] * delta


def evening(plate, n):
    t = n / 24
    if t < 3.125:
        return plate
    gain = ramp(t, 3.125, 3.85)
    bank = plate[:600, :720]
    dst = bank.astype("f")
    for start, span, strength, points, sx, sy in ROOMS:
        a = gain * strength * ramp(t, start, start + span)
        if a:
            for x, y in points:
                patch(dst, bank, x, y, sx, sy, a, "room" if a > 0 else "shade")
    for mid, width, x, y, sx, sy, strength in SHADE:
        v = (t - mid) / width
        if abs(v) < 3.2:
            patch(
                dst,
                bank,
                x,
                y,
                sx,
                sy,
                -gain * strength * math.exp(-0.5 * v * v),
                "shade",
            )
    for i, (x, y, rx, mid) in enumerate(QUAY):
        # Source and reflected energy have the same timing. The river still
        # supplies the shape, phase and current through its own moving pixels.
        shade = math.exp(-0.5 * ((t - mid) / 0.41) ** 2)
        amount = gain * (
            0.069 * math.sin(2.1 * t + 3 * i)
            + 0.052 * math.sin(3.7 * t + 1.3 * i)
            - 0.57 * shade
        )
        patch(dst, bank, x, y, 14, 13, amount, "shade")
        patch(dst, bank, rx, 577, 26, 16, amount * 0.73, "water")
    result = plate.copy()
    result[:600, :720] = np.rint(dst).clip(0, 255).astype("uint8")
    return result
