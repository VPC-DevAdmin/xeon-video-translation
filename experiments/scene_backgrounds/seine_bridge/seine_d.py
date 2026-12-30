"""Seine D. Match reflected skylight and vary the practical lights in scene space."""

import cv2 as cv
import numpy as np
from river import Traffic, W, smooth
from seine_c import LAMPS, Evening

# Relative output, apparent radius and blue fraction, in quay.png lamp order.
# Each fixture keeps its settings throughout the shot. No frame-wise randomness.
FIXTURES = (
    (1.26, 1.13, 0.31),
    (0.76, 0.92, 0.18),
    (1.23, 1.10, 0.24),
    (0.90, 1.02, 0.16),
    (1.34, 1.14, 0.31),
    (1.04, 1.02, 0.20),
    (0.73, 0.92, 0.32),
    (1.07, 1.08, 0.23),
    (0.84, 0.96, 0.19),
    (1.24, 1.12, 0.28),
    (0.69, 0.88, 0.17),
    (0.74, 1.00, 0.20),
    (1.18, 1.13, 0.32),
    (0.91, 1.04, 0.26),
)


def lamp_energy():
    y, x = np.indices((160, 1920), dtype="f")
    y += 160
    out = np.zeros((160, 1920, 3), "f")
    for (cx, cy), (power, radius, blue) in zip(LAMPS, FIXTURES, strict=True):
        dx, dy = x - cx * 1920 / W, y - cy * 1080 / 941
        sigma = (6.5 if cx > 1550 else 5.8) * radius
        # Defocused glass, then a larger, warmer scattering footprint.
        r2 = (dx**2 + dy**2) / (2 * sigma**2)
        bulb = np.exp(-r2)
        haze = np.exp(-r2 / 11)
        color = np.array([1, 0.426 + 0.62 * blue, blue], "f")
        out += (power * 2.89 * bulb)[:, :, None] * color
        out += (power * haze)[:, :, None] * np.array([0.22, 0.065, 0.01], "f")
    return out


class Deck(Traffic):
    """Irregular queues with continuous speeds and pole occlusion."""

    def __init__(self):
        super().__init__()
        self.cars = []
        rng = np.random.default_rng(506)
        for sign, speed in [(1, 74), (-1, 85)]:
            pos = -1450 if sign > 0 else -80
            while pos < (1660 if sign > 0 else 3110):
                # Spacings exceed car length plus maximum differential excursion.
                self.cars.append(
                    (
                        pos,
                        sign * speed,
                        rng.uniform(29, 43),
                        rng.uniform(0.68, 1.38),
                        rng.uniform(0, 2 * np.pi),
                        rng.uniform(0.50, 0.97),
                        rng.uniform(-1, 16),
                    )
                )
                pos += rng.choice(
                    [rng.uniform(82, 145), rng.uniform(185, 372)], p=[0.67, 0.33]
                )

    def draw(self, frame, t):
        layer = frame[227:273]
        # Far lane first. Use the clear mask for both emission and car bodies.
        for start, speed, length, power, phase, temp, slow in self.cars:
            sign = np.sign(speed)
            anchor = (
                start
                + speed * t
                + 6 * np.sin(0.67 * t + phase)
                - sign * 7 * np.tanh((t - slow) / 0.69)
            )
            lo, hi = max(0, int(anchor) - 59), min(W, int(anchor) + 60)
            if hi <= lo:
                continue
            sl = np.s_[:, lo:hi]
            dx = (self.x[sl] - anchor) * sign
            dy = self.road[sl] - self.y[sl] - (2.6 if speed > 0 else 0)
            cover = self.clear[sl]
            car = smooth((length * 0.53 - abs(dx)) / 3) * smooth(
                (8.4 - dy - 0.30 * np.maximum(abs(dx) - 7, 0)) / 2
            )
            patch = layer[sl]
            patch += (car * cover)[:, :, None] * (power * 48 - patch) * 0.87
            # A brief red increase precedes the moment of slowest travel.
            brake = np.exp(-(((t - slow + 0.33) / 0.47) ** 2))
            head = np.array([255, 184 + 61 * temp, 255 * temp], "f")
            tail = np.array([249, 36, 18], "f")
            for side, color, gain in [
                (1, head, 1.75 if speed < 0 else 0.89),
                (-1, tail, (1.53 if speed > 0 else 0.75) + 1.13 * brake),
            ]:
                r2 = ((dx - side * length * 0.403) / 4.2) ** 2 + ((dy - 4.6) / 3.5) ** 2
                emit = np.exp(-0.5 * r2) + 0.16 * np.exp(-0.077 * r2)
                patch += (power * gain * cover * emit)[:, :, None] * color


class Silver(Evening):
    def __init__(self):
        super().__init__()
        self.traffic = Deck()
        # Match the sky and water together. Protect the skyline, roof lights
        # and trees by selecting the sky's blue value and chroma.
        sky = self.base[:206]
        blue = sky[:, :, 2]
        clear = smooth((blue - 139) / 36) * smooth((blue - sky[:, :, 0] - 12) / 25)
        sky += clear[:, :, None] * np.array([18, 21, 21], "f")
        # Raise the diffuse sky return, retaining darker grazing shadows along
        # the bridge, beneath the mooring and in the sheltered right corner.
        x, y = self.x, self.y
        r, g, b = self.texture.transpose(2, 0, 1)
        sun = smooth((r - b + 5) / 72)
        light = smooth((g - 31) / 66) * (1 - 0.94 * sun)
        open_sky = 0.69 + 0.31 * smooth((y - 356) / 43)
        open_sky *= 1 - 0.48 * smooth((x - 1245) / 210)
        open_sky *= 1 - 0.16 * smooth((y - 497) / 170)
        # Low frequency variations break the even brightness between columns.
        open_sky *= (
            0.96
            + 0.06 * np.sin(0.011 * x + 0.012 * y)
            + 0.035 * np.sin(0.049 * y - 0.005 * x)
        )
        wet = self.water[self.strip]
        # Lamp output also changes the corresponding existing reflection.
        gain = np.interp(x, [c for c, _ in LAMPS], [p for p, _, _ in FIXTURES]).astype(
            "f"
        )
        reflection = sun * wet * (0.42 + 0.87 * (gain - 1))
        self.texture += (light * wet * open_sky)[:, :, None] * np.array(
            [72, 64, 52], "f"
        )
        self.texture += reflection[:, :, None] * np.array([34, 41, 31], "f")
        self.mean = cv.GaussianBlur(self.texture, (0, 0), 6, sigmaY=2.9)
