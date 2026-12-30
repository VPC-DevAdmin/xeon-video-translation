"""Larger, independently switchable changes to the V11C city plate."""

import math

import cv2 as cv
import numpy as np

from cities import W, blur, ramp
from korzo_v10 import BudapestPlate
from third import region

TRIALS = {"V13A": "A", "V13B": "B", "V13C": "C", "V13D": "D", "V13Mix": "ABCD"}


def grade(base, effects):
    rgb = base[:486]
    y, x = np.mgrid[:486, :W].astype("f")
    bridge = region("Budapest")[:486]
    luma = rgb @ np.float32([0.2126, 0.7152, 0.0722])
    # Build both masks from the unchanged exposure so mix order is deterministic.
    if "D" in effects:
        # Broad lighting of the castle, tower caps, masonry and illuminated deck.
        # Keep isolated lamp cores on the hillside and the sky at their original levels.
        castle = (1 - ramp(x, 520, 552)) * (1 - ramp(y, 215, 259))
        warm = ramp(rgb[..., 0] - rgb[..., 2], -3, 41)
        footprint = blur(warm * ramp(luma, 80, 170), 9)
        pools = np.maximum(castle, bridge) * ramp(footprint, 0.02, 0.29)
        trim = 0.20 * pools * ramp(luma, 68, 149)
    if "A" in effects:
        # A single airlight colour retains low-frequency recession as well as
        # reducing small-scale contrast. Preserve sky, bank, cables and piers.
        sky = ramp(rgb[..., 2] - rgb[..., 0], 15, 39) * ramp(luma, 109, 148)
        weight = (1 - bridge) * (1 - sky) * (1 - ramp(y, 330, 462))
        weight *= 1 - 0.74 * ramp(luma, 156, 232)
        air = np.float32([109, 123, 144])
        rgb += 0.29 * weight[..., None] * (air - rgb)
    if "D" in effects:
        rgb *= 1 - trim[..., None]


def deck(frame, t):
    # Follow the visible upper lip of the road, including the bend beyond the tower.
    lane = frame[309:454, 820:]
    y, x = np.mgrid[309:454, 820:W].astype("f")
    occlusion = np.ones_like(x)
    for l, r in [(976, 1020), (1084, 1114), (1400, 1477), (1594, 1649)]:
        occlusion *= 1 - ramp(x, l - 5, l + 5) * (1 - ramp(x, r - 5, r + 5))
    glow = np.zeros_like(lane)
    for side in (0, 1):
        color = np.float32([1, 0.95, 0.88] if not side else [1, 0.065, 0.027])
        for k, seed in enumerate([0, 58, 145, 256, 332, 431, 507, 626, 698, 817]):
            u = ((seed + side * 36) / 930 + (1 - 2 * side) * t * 0.061) % 1
            px = 841 + 861 * u / (1.69 - 0.69 * u)
            gain = ramp(px, 864, 918) * (1 - ramp(px, 1645, 1670))
            if not gain:
                continue
            py = (
                np.interp(
                    px,
                    [841, 881, 959, 1030, 1170, 1358, 1468, 1672],
                    [426, 421, 409, 402, 390, 380, 377, 376],
                )
                - 4
                - 5 * side
            )
            a, b = max(0, int(px) - 820 - 45), min(W - 820, int(px) - 820 + 46)
            sx, sy = x[:, a:b] - px, y[:, a:b] - py
            radius = 4.7 + 2.95 * u
            pair = 0
            for off in (-1, 1):
                d = ((sx + off * (1.6 + 2 * u)) ** 2 + sy**2) / radius**2
                pair += 0.41 * (1 - ramp(d, 0.26, 2.3)) + 0.125 * np.exp(-d * 0.17)
            power = (
                (97 if not side else 73)
                * gain
                * (0.93 + 0.10 * math.sin(0.79 * t + 2.1 * k))
            )
            glow[:, a:b] += (
                pair[..., None] * power * color * (1.90 if not side else 2.0)
            )
    # Allow colour to remain visible against warm stone and existing deck lights.
    lane += glow * (1 - lane / 300) * occlusion[..., None]


class BudapestV13(BudapestPlate):
    def __init__(self, key):
        super().__init__("V11C")
        self.effects = TRIALS[key]
        grade(self.base, self.effects)
        if "B" in self.effects:
            self.deck = deck
        if "C" in self.effects:
            # Keep the original reflection axes and widen their footprint.
            # The fixed masks contain the V11C shore and palace illumination.
            self.fixed_lamps = self.lamps.copy()
            self.fixed_castle = self.castle.copy()

            def broaden(m, s):
                return cv.GaussianBlur(m, (0, 0), s, sigmaY=2)

            # Preserve the original peak when spreading a narrow lamp. Limit
            # overlap using the same distance falloff as the V11C source.
            width = 5.2 + 0.081 * np.maximum(self.y - 495, 0)
            envelope = np.exp(-np.maximum(self.y - 499, 0) / 63)
            self.spread = np.minimum(
                broaden(self.lamps, 18) * np.hypot(width, 18) / width, envelope
            )
            self.facade = broaden(self.castle, 29)
            self.phase1 = self.x * 0.018 + self.y * 0.044
            self.phase2 = self.x * 0.029 - self.y * 0.065

    def river(self, frame, n, t, wan_frame):
        if "C" in self.effects:
            # Vary reflected energy, leaving the actual ripples and drift to D6.
            # Apply before boat contact, wake, lens and railing occlusion.
            group = 0.62 * np.sin(self.phase1 + 1.38 * t) + 0.38 * np.sin(
                self.phase2 + 1.97 * t
            )
            self.lamps = self.fixed_lamps + self.spread * (0.68 + 0.20 * group)
            self.castle = self.fixed_castle + self.facade * (0.68 + 0.20 * group)
        super().river(frame, n, t, wan_frame)
