"""Seine C. Background changes only. Coordinates are at the 1672 x 941 plate."""

import cv2 as cv
import numpy as np
from river import Scene, W, smooth

# Centers of the actual lamps in quay.png, excluding the warm facade and windows.
LAMPS = [
    (40, 198),
    (146, 204),
    (228, 208),
    (312, 214),
    (436, 220),
    (616, 209),
    (695, 217),
    (968, 208),
    (1029, 217),
    (1339, 213),
    (1373, 221),
    (1582, 229),
    (1619, 218),
    (1666, 203),
]


def lamp_energy():
    """Excess radiance in linear RGB. Add before focus, well before clipping."""
    y, x = np.indices((160, 1920), dtype="f")
    y += 160
    energy = np.zeros((160, 1920, 3), "f")
    for cx, cy in LAMPS:
        side = cx > 1550
        center = cx * 1920 / 1672
        sl = np.s_[:, max(0, int(center) - 84) : int(center) + 85]
        r2 = (x[sl] - center) ** 2 + (y[sl] - cy * 1080 / 941) ** 2
        # The prominent bankside lanterns cover more pixels and need less
        # core gain than the tiny paired lamps on the bridge.
        core = np.exp(-r2 / (2 * (6.6 if side else 5.6) ** 2))
        glow = np.exp(-r2 / (2 * (21 if side else 16) ** 2))
        energy[sl] += core[:, :, None] * np.array([2.62, 1.55, 0.61], "f")
        energy[sl] += glow[:, :, None] * np.array([0.196, 0.061, 0.009], "f")
    return energy


def limestone(base, water):
    """Weather in fixed stone coordinates with mineral streaks and varied blocks."""
    stone = base[486:843]
    rng = np.random.default_rng(3407)
    y, x = np.indices(stone.shape[:2], dtype="f")
    y += 486

    def field(h, w):
        return cv.resize(
            rng.normal(size=(h, w)).astype("f"),
            (W, len(y)),
            interpolation=cv.INTER_CUBIC,
        )

    # Match the stone joints already in the plate. Separate plinth staining
    # from wear on the upper coping and retain the actual carved contours.
    gap = cv.dilate(water[486:843], np.ones((7, 7), "uint8"))
    # Rightmost gap contains both the river and the distant quay.
    gap[54:251, 1584:] = np.maximum(gap[54:251, 1584:], 0.94)
    on_stone = (1 - gap) * smooth((y - 486) / 4) * smooth((843 - y) / 5)
    centers = [33, 141, 245, 348, 451, 554, 1116, 1222, 1328, 1434, 1539, 1647]
    carved = smooth((y - 534) / 10) * smooth((753 - y) / 12)
    foot = smooth((y - 758) / 12)
    coping = smooth((535 - y) / 6)
    cut = smooth((y - 495) / 7)
    tone = np.zeros_like(x)
    for cx, contrast in zip(
        centers,
        (-0.07, 0.09, -0.15, 0.02, -0.04, 0.04, -0.03, 0.06, -0.08, 0.015, -0.12, 0.04),
    ):
        tone += contrast * smooth((49 - abs(x - cx)) / 8)
    grain = field(58, 280)
    stains = field(13, 62)
    veins = field(8, 170)
    rain = np.maximum(veins - 0.32, 0) * np.exp(-np.maximum(0, y - 505) / 32) * cut
    dirt = smooth((y - 789) / 50) * np.maximum(0, field(5, 75) + 0.60)
    wear = 0.050 * grain + 0.066 * stains + 0.039 * field(6, 19)
    wear += carved * tone + foot * 0.055 * field(3, 21) - rain * 0.18 - dirt * 0.14
    wear += coping * (0.06 * field(4, 20) - 0.11 * cut) + 0.09 * (1 - cut)
    # Small chips and mineral marks at exposed ledges. No changing noise
    # on rigid material, no displacement of the balustrade's silhouette.
    pits = np.zeros_like(x)
    for _ in range(560):
        row = int(rng.choice([14, 43, 276, 302, 334]) + rng.normal() * 4)
        cv.ellipse(
            pits,
            (int(rng.integers(W)), row),
            (int(rng.integers(1, 7)), int(rng.integers(1, 3))),
            float(rng.normal() * 14),
            0,
            360,
            float(rng.uniform(-0.42, 0.13)),
            -1,
        )
    wear += cv.GaussianBlur(pits, (0, 0), 0.8)
    color = field(8, 39) * 0.026
    shift = wear[:, :, None] + color[:, :, None] * np.array([1.1, 0.08, -1.1], "f")
    stone *= 1 + on_stone[:, :, None] * np.clip(shift, -0.43, 0.33)


def course(t):
    """Stern track fitted to the first 4.8 s of reference motion."""
    x = 273 - 41 * t - 0.30 * t**3
    # Slightly closing range. Couple apparent size and waterline height.
    z = 1 - 0.011 * t
    y = 416 + 160 * (1 / z - 1)
    return x, y, 0.772 / z


def surface(x, t):
    # Long waves, evaluated at two points on the actual moving hull.
    return (
        1.18 * np.sin(0.0091 * x + 2.05 * t)
        + 0.74 * np.sin(0.017 * x - 1.91 * t + 1.27)
        + 0.29 * np.sin(0.029 * x + 3.63 * t)
    )


class Evening(Scene):
    def __init__(self):
        super().__init__()
        limestone(self.base, self.water)
        # Lift the existing broken paths of reflected lamplight. This is
        # done before the common wave sampler so the highlights move with it.
        gold = (
            smooth((self.texture[:, :, 0] - self.texture[:, :, 2] - 5) / 83) * self.flow
        )
        self.texture += gold[:, :, None] * np.array([52, 33, 9], "f")
        self.mean = cv.GaussianBlur(self.texture, (0, 0), 6, sigmaY=2.9)
        # Lift only illuminated cabin glass, retaining mullions and hull.
        cabin = self.cruise[389:423, 275:604]
        lit = smooth((cabin[:, :, 0] - cabin[:, :, 2] - 23) / 74) * smooth(
            (cabin[:, :, 0] - 78) / 132
        )
        cabin += lit[:, :, None] * np.array([93, 54, 16], "f")
        # Invert the monotonic course once: the wake should remain where
        # the stern passed even as the boat speeds up and encounters waves.
        times = np.linspace(5.6, -10, 1401)
        xx = course(times)[0]
        self.passage = np.interp(np.arange(700), xx, times).astype("f")[None, :]

    def tour(self, f, t):
        if t > 12:
            return
        stern, center, scale = course(t)
        y, x = np.indices((149, 700), dtype="f")
        y += 336
        water = self.water[336:485, :700]
        roi = f[336:485, :700]
        age = t - self.passage
        trail = course(self.passage)[1] - 1 + 0.37 * surface(x, self.passage)
        phase = np.sin(0.086 * x + 0.38 * y - 3.86 * t) + 0.61 * np.sin(
            0.23 * x - 0.63 * y + 5.02 * t
        )
        # Turbulent wash breaks up and spreads as two dimmer divergent ridges.
        # The deposited wake advects slowly with current instead of sticking
        # to the boat. Smooth cutoff at six seconds behind the stern.
        offset = y - trail + phase * 1.35
        a = age.clip(0, 6)
        ridge = np.abs(offset) - 1.8 - 3.5 * a
        foam = np.exp(-((ridge / (2 + 0.67 * a)) ** 2)) * (0.36 + 0.17 * phase)
        foam += np.exp(-((offset / (2.9 + 1.04 * a)) ** 2)) * (
            0.62 + 0.19 * np.sin(0.24 * x + 0.7 * y + 2.3 * t)
        )
        foam *= (
            smooth((age + 0.14) / 0.27) * np.exp(-0.44 * a) * smooth((6 - age) / 1.6)
        )
        roi += (water * foam)[:, :, None] * (np.array([208, 220, 233], "f") - roi)
        if stern < -12:
            return
        # Sample broad surface slope across the length. Rotate the whole
        # vessel about the contact point. Never bend its roof or windows.
        aft = surface(stern, t)
        bow = surface(stern - 415 * scale, t)
        angle = (aft - bow) / (415 * scale)
        dx = x - stern
        dy = y - center - aft
        u = (620 + (dx + angle * dy) / scale).astype("f")
        v = (430 + (dy - angle * dx) / scale).astype("f")
        # Project the waterline using the measured keel and spread each
        # window's return in broken horizontal streaks below the hull.
        keel = np.interp(
            u,
            [141, 158, 193, 320, 425, 520, 599, 620],
            [421, 442, 446, 446, 442, 437, 434, 430],
        ).astype("f")
        depth = (v - keel) * scale
        wet = water * smooth((u - 145) / 12) * smooth((623 - u) / 10)
        sub = np.maximum(depth, 0)
        rx = u + phase * (5 + 0.29 * sub) + 6 * np.sin(0.72 * y + 3.4 * t)
        ry = 401 + 5 * phase + 6 * np.sin(0.42 * y - 2.1 * t + 0.08 * x)
        reflected = cv.remap(self.cruise, rx, ry, cv.INTER_LINEAR)
        sparkle = smooth((reflected[:, :, 0] - 86) / 115)
        strength = wet * smooth((depth + 2) / 4) * np.exp(-sub / 43)
        roi += strength[:, :, None] * (
            sparkle[:, :, None] * (reflected - roi) * 0.88 - 0.17 * roi
        )
        contact = wet * np.exp(-(((depth - 2 - phase * 0.77) / 6) ** 2))
        roi *= 1 - 0.52 * contact[:, :, None]
        hull = cv.remap(self.cruise, u, v, cv.INTER_LINEAR)
        alpha = cv.remap(self.hull, u, v, cv.INTER_LINEAR)
        roi += alpha[:, :, None] * (hull - roi)
