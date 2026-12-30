"""Low-amplitude, continuous background activity for three fixed 1080p cameras.

Geometry is in original delivery coordinates. Clocks run for one minute with
integer temporal harmonics. Nothing here changes the foreground or its light.
"""

from math import cos, sin, tau

import cv2
import numpy as np

# Layouts are valid only for these *sharp* source plates.
SOURCES = {
    "london": "c703314a57e11a08244fac99173363af6404a6e7ecb816ed1bd019f5d91dda98",
    "fuji": "bf68ae6d2434696a793ee973e956bf2960cfe2559b15db8b8f517f8a41c74e78",
    "canyon": "d45428b244cdf589d056269087de2b0ce8d14704ad1b5d5ffa306947c1ebc800",
}
PERIOD = 60


def _poly(img, pts, color):
    cv2.fillPoly(
        img, [np.rint(np.array(pts) * 16).astype(np.int32)], color, cv2.LINE_AA, shift=4
    )


def _soften(img, original, sigma):
    # Blur only the contribution of the new objects, preserving static detail.
    diff = cv2.GaussianBlur(img.astype(np.float32) - original, (0, 0), sigma)
    return np.rint(original + diff).clip(0, 255).astype(np.uint8)


def _traffic(frame, t):
    # Lock vehicles to two lanes. Stationary tower arches occlude both lanes.
    deck = frame[477:524, :1152]
    cars = deck.copy()
    paint = [(83, 79, 79), (161, 166, 171), (118, 97, 88), (100, 91, 134)]
    for lane, (speed, positions) in enumerate(
        [
            (
                40,
                [74, 222, 446, 578, 687, 989, 1211, 1426, 1537, 1737, 1984, 2180, 2320],
            ),
            (-35, [52, 132, 283, 557, 763, 850, 1110, 1325, 1532, 1611, 1895, 2048]),
        ]
    ):
        for i, at in enumerate(positions):
            x = (at + speed * t + 80) % (abs(speed) * PERIOD) - 80
            if x > 1200:
                continue
            y = 35 + 0.000023 * (x - 552) ** 2 + lane * 1.8
            if lane == 0 and i in (2, 9):
                # Double decker. The bottom sits behind the bridge railing.
                for left, right, top, bottom, c in [
                    (-25, 25, -20, 0, (81, 76, 162)),
                    (-24, 24, -19, -18, (148, 142, 180)),
                    (-24, 24, -17, -11, (103, 91, 95)),
                    (-24, 24, -8, -3, (89, 79, 92)),
                ]:
                    _poly(
                        cars,
                        [
                            (x + left, y + top),
                            (x + right, y + top),
                            (x + right, y + bottom),
                            (x + left, y + bottom),
                        ],
                        c,
                    )
                for dx in range(-18, 24, 7):
                    cv2.line(
                        cars,
                        (round(x + dx), round(y - 17)),
                        (round(x + dx), round(y - 2)),
                        (78, 78, 148),
                        1,
                    )
            else:
                c = paint[(i + lane) % len(paint)]
                _poly(
                    cars,
                    [
                        (x - 11, y),
                        (x - 10, y - 5),
                        (x - 6, y - 6),
                        (x - 4, y - 9),
                        (x + 4, y - 9),
                        (x + 8, y - 5),
                        (x + 11, y - 4),
                        (x + 11, y),
                    ],
                    c,
                )
                _poly(
                    cars,
                    [(x - 6, y - 5), (x - 3, y - 8), (x + 3, y - 8), (x + 6, y - 5)],
                    (100, 91, 87),
                )
    for lo, hi in [(0, 267), (405, 707), (853, 1028)]:
        deck[:, lo:hi] = _soften(cars[:, lo:hi], deck[:, lo:hi], 2.1)


def _vessel(frame, t, london):
    # Boats cross in a single direction. Each wraps beyond the visible channel.
    if london:
        x = (t * 34 + 455) % 2040 - 310
        y = 616 - 0.010 * x
        length = 109
    else:
        x = (640 - t * 34 + 120) % 2040 - 120
        y = 662 + 0.006 * x
        length = 43
    if x < -280 or x > frame.shape[1] + 280:
        return
    y += 0.45 * sin(tau * t * 23 / PERIOD)
    x0, x1 = max(0, int(x) - 300), min(1920, int(x) + 300)
    y0 = int(y) - 54
    tile = frame[y0 : y0 + 96, x0:x1]
    boat = tile.copy()
    scale = length / 120

    def shape(pts, color):
        _poly(
            boat,
            [
                (x - x0 + u * scale * (1 if london else -1), y - y0 + v * scale)
                for u, v in pts
            ],
            color,
        )

    # Wake and broken hull reflection on the near side.
    shape([(-267, 12), (-56, 0), (56, 0), (-86, 4)], (214, 212, 210))
    shape([(-224, -3), (-50, -2), (33, 0), (-98, 2)], (235, 234, 230))
    shape([(-46, 3), (49, 1), (34, 6), (-39, 6)], (141, 137, 130))
    shape([(-59, -9), (62, -9), (50, 0), (-52, 0)], (103, 88, 75))
    shape([(-58, -13), (60, -12), (55, -8), (-58, -8)], (203, 201, 198))
    shape([(-50, -21), (34, -21), (46, -12), (-52, -12)], (221, 219, 217))
    shape([(-49, -19), (33, -19), (40, -13), (-49, -13)], (101, 91, 78))
    for u in (-42, -33, -27, -13, 5, 12, 24):
        shape([(u, -20), (u + 1, -20), (u + 1, -12), (u, -12)], (223, 223, 222))
    shape([(10, -27), (30, -27), (33, -21), (9, -21)], (117, 106, 100))
    shape([(8, -28), (33, -28), (33, -26), (8, -26)], (213, 211, 209))
    shape([(-13, -22), (-13, -32), (-12, -32), (-12, -22)], (97, 90, 80))
    softened = _soften(boat, tile, 2.45 if london else 1.65)
    xx = np.arange(x0, x1)[None, :]
    yy = np.arange(y0, y0 + 96)[:, None]
    if london:
        # Foreground stone wall hides the boat as it reaches the right bank.
        visibility = np.clip((647 - 0.063 * xx - yy) / 4, 0, 1)
    else:
        # Far shore hides the launch before it reaches the right-hand spit.
        visibility = np.clip((1720 - xx) / 60, 0, 1)
    # Break up the reflection with short wavelets. Fade the outer wake.
    aft = (x - xx) * (1 if london else -1) / scale
    ripples = np.sin((yy - y) * 1.4 + 0.12 * xx + 67 * tau * t / PERIOD)
    visibility = visibility * np.where(yy > y, 0.65 + 0.28 * ripples, 1.0)
    visibility *= np.clip((258 - aft) / 182, 0, 1)
    tile[:] = np.rint(
        tile + (softened.astype(np.float32) - tile) * visibility[..., None] * 0.88
    )


class Water:
    """A perspective wave field with irregular, advecting facets and fixed banks."""

    def __init__(self, plate, london):
        self.london = london
        self.row = 578 if london else 590
        self.w = 944 if london else 1792
        self.h = 72 if london else 490
        self.plate = plate[self.row : self.row + self.h, : self.w]
        yy, xx = np.mgrid[: self.h, : self.w].astype(np.float32)
        self.xx, self.yy = xx, yy
        if london:
            mask = np.minimum(yy - 24, 66 - xx * 0.063 - yy)
        else:
            # Outline the open lake, including the bend below the wooded spit.
            bank = np.interp(
                yy,
                [0, 29, 54, 95, 144, 190, 266, 327, 410, 490],
                [1480, 1650, 1770, 1690, 1590, 1528, 1300, 1150, 926, 694],
            )
            mask = np.minimum(yy - 23, (bank - xx) * 0.42)
        self.mask = np.clip(mask / 12, 0, 1).astype(np.float32)
        # Low resolution wave samples, not a sequence of warped source frames.
        h, w = self.h // 2, self.w // 4
        v, u = np.mgrid[:h, :w].astype(np.float32)
        dist = 1 + v / h * 1.5
        rng = np.random.default_rng(791)
        self.modes = []
        for _ in range(17):
            freq = rng.uniform(0.55, 2.9)
            phase = freq * (
                v / dist + rng.uniform(-0.31, 0.31) * (u - w / 2) / dist
            ) + rng.uniform(0, tau)
            omega = round(24 * np.sqrt(freq)) * rng.choice([-1, 1])
            self.modes.append((np.sin(phase), np.cos(phase), omega))

    def draw(self, out, t):
        angle = t * tau / PERIOD
        wave = (
            sum(a * cos(angle * k) + b * sin(angle * k) for a, b, k in self.modes)
            * 0.30
        )
        slope = cv2.resize(wave, (self.w, self.h), interpolation=cv2.INTER_LINEAR)
        slope *= self.mask
        # Integrate the small change in reflected radiance from the water normal.
        bend = slope * (0.75 if self.london else 1.3 + self.yy * 0.007)
        refl = cv2.remap(
            self.plate,
            self.xx,
            self.yy + bend,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        delta = 2.1 * slope + 0.65 * np.maximum(0, slope - 0.6) ** 2
        out[self.row : self.row + self.h, : self.w] = (
            np.rint(refl + delta[..., None]).clip(0, 255).astype(np.uint8)
        )
        _vessel(out, t, self.london)
        if self.london:
            _traffic(out, t)


def _glider(frame, t):
    # Project a banking bird from a shallow, tilted orbit. Heading and wing
    # orientation follow the path tangent. Vertical wing motion is infrequent.
    a = t * tau / PERIOD
    phase = 3 * a - 1.42
    cx = 427 + 335 * sin(phase) + 46 * sin(a)
    cy = 171 + 53 * cos(phase) - 55 * sin(2 * a + 0.35)
    x, y = round(cx), round(cy)
    z = 0.79 + 0.18 * cos(phase)
    dx, dy = cos(phase), -sin(phase)
    tile = frame[y - 36 : y + 36, x - 36 : x + 36]
    bird = tile.copy()

    def project(fwd, side, up):
        return (
            36 + cx - x + (dx * fwd - dy * side) * z,
            36 + cy - y + (0.18 * (dy * fwd + dx * side) - up) * z,
        )

    color = (100, 94, 91)
    # A narrow body, fanned tail, two jointed wings and separated primaries.
    _poly(
        bird,
        [
            project(u, v, 0)
            for u, v in [
                (6, 0),
                (1, -1.6),
                (-5, -1),
                (-8, -2),
                (-8, 2),
                (-4, 1),
                (1, 1.6),
            ]
        ],
        color,
    )
    beat = sin(151 * a) * max(0, cos(7 * a)) ** 16
    for sign in (-1, 1):

        def joint(u, v, side=sign):
            lift = 0.27 * v + 0.33 * v * side + beat * (0.18 * v + 0.43 * max(0, v - 6))
            return project(u, side * v, lift)

        _poly(
            bird,
            [
                joint(u, v)
                for u, v in [
                    (2, 0),
                    (3, 6),
                    (4, 10),
                    (1, 15),
                    (0, 17),
                    (-1, 14),
                    (-3, 16),
                    (-2, 13),
                    (-4, 13),
                    (-2, 9),
                    (-3, 5),
                    (-3, 0),
                ]
            ],
            color,
        )
    tile[:] = _soften(bird, tile, 1.6)


class Canyon:
    def __init__(self):
        # Broad wind-driven shadows travel across the basin, never the sky.
        y, x = np.mgrid[:135, :240].astype(np.float32)
        self.x = x / 240 * tau
        self.y = y / 135 * tau
        self.matte = np.clip((y - 39) / 6, 0, 1) * np.clip((114 - y) / 19, 0, 1)

    def draw(self, out, t):
        a = t * tau / PERIOD
        field = (
            np.sin(self.x * 2.2 + self.y * 1.5 - 2 * a)
            + 0.48 * np.cos(3 * self.x - self.y * 2.2 - 3 * a)
            + 0.30 * np.sin(6 * self.x + 1.4 * self.y - 5 * a)
        )
        gain = 1 - 0.071 * self.matte * np.clip((field + 0.48) / 1.68, 0, 1)
        shade = cv2.resize(gain, (1920, 1080), interpolation=cv2.INTER_CUBIC)
        out[:] = np.rint(out * shade[..., None]).clip(0, 255).astype(np.uint8)
        _glider(out, t)


class Ambient:
    def __init__(self, plate, scene):
        name = scene["scene"]
        if (
            plate.shape != (1080, 1920, 3)
            or name not in SOURCES
            or scene["source_sha256"] != SOURCES[name]
        ):
            raise ValueError("Ambient layout requires its original 1080p scene")
        self.plate = plate
        self.action = Canyon() if name == "canyon" else Water(plate, name == "london")

    def frame(self, seconds):
        out = self.plate.copy()
        self.action.draw(out, seconds % PERIOD)
        return out
