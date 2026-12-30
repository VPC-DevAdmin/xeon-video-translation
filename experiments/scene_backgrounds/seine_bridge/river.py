"""Seine A. Native plate coordinates, RGB. Time is in seconds."""

import subprocess
import sys
from pathlib import Path

import cv2 as cv
import numpy as np

H, W = 941, 1672
FPS = 25
FOLDER = Path(__file__).parent


def smooth(v):
    z = np.clip(v, 0, 1)
    return z * z * (3 - 2 * z)


def polygon(shape, vertices, sigma=0.8):
    m = np.zeros(shape, "f")
    cv.fillPoly(m, [np.int32(vertices)], 1)
    return cv.GaussianBlur(m, (0, 0), sigma)


def plate(name):
    f = cv.imread(str(FOLDER / name))
    if f is None or f.shape != (H, W, 3):
        raise ValueError(f"Expected a registered {W} x {H} plate for {name}")
    return f[:, :, ::-1].astype("f")


def water_mask():
    mask = polygon(
        (H, W),
        [
            (0, 360),
            (298, 353),
            (390, 352),
            (391, 347),
            (581, 343),
            (581, 356),
            (706, 356),
            (708, 341),
            (933, 334),
            (934, 358),
            (1038, 360),
            (1039, 330),
            (1305, 325),
            (1306, 362),
            (1388, 362),
            (1388, 321),
            (1523, 319),
            (1494, 363),
            (1498, 457),
            (1520, 484),
            (0, 484),
        ],
        1,
    )
    # Water is also visible through the masonry. Follow the carved profile
    # independently on each side, keeping both stone and the quay dry.
    y, x = np.indices((197, W), dtype="f")
    width = np.interp(
        y,
        [
            0,
            5,
            12,
            16,
            22,
            28,
            39,
            43,
            53,
            70,
            92,
            98,
            105,
            119,
            128,
            137,
            158,
            168,
            176,
            196,
        ],
        [
            44,
            44,
            37,
            31,
            23,
            21,
            21,
            16,
            16,
            17,
            23,
            33,
            39,
            42,
            41,
            37,
            22,
            33,
            45,
            46,
        ],
    )
    for start, stop, centers in [
        (0, 617, [33, 141, 245, 348, 451, 554]),
        (1050, W, [1116, 1222, 1328, 1434, 1539, 1647]),
    ]:
        gap = np.ones_like(x[:, start:stop])
        for c in centers:
            gap *= smooth((abs(x[:, start:stop] - c) - width[:, start:stop]) / 3)
        if start:
            gap *= smooth((y[:, start:stop] - (x[:, start:stop] - 1578) * 0.66) / 4)
        mask[540:737, start:stop] = (
            gap * smooth(y[:, start:stop] / 3) * smooth((196 - y[:, start:stop]) / 3)
        )
    return mask


class Scene:
    def rail_mask(self):
        """Optional plate-specific refinement before depth, lighting and flow."""

    def __init__(self):
        self.base = plate("quay.png")
        self.cruise = plate("cruise.png")
        # Keep blue-hour contrast behind the face while retaining bright
        # points. The rail is closer and sees a little less of the sky.
        y = np.arange(H, dtype="f")[:, None]
        self.water = water_mask()
        self.rail_mask()
        self.depth = np.where(
            y < 485, 0.64 + 0.36 * smooth((409 - y) / 67), 0.03 + 0.61 * self.water
        )
        self.depth[845:] = 0.0
        bright = smooth((self.base[:, :, 0] - 185) / 64)
        self.base *= (0.87 + 0.13 * bright - 0.05 * smooth((y - 485) / 90))[:, :, None]
        # Bright glass lamp interiors stay luminous after the common lens.
        bulbs = self.base[180:244]
        emit = smooth((bulbs[:, :, 0] - 143) / 80) * smooth(
            (bulbs[:, :, 0] - bulbs[:, :, 2] - 21) / 44
        )
        bulbs += cv.GaussianBlur(emit, (0, 0), 3)[:, :, None] * np.array(
            [106, 49, 4], "f"
        )
        self.barge = polygon(
            (H, W),
            [
                (1334, 448),
                (1348, 408),
                (1348, 381),
                (1367, 369),
                (1391, 361),
                (1433, 354),
                (1441, 345),
                (1447, 345),
                (1449, 354),
                (1479, 365),
                (1490, 395),
                (1492, 440),
                (1493, 461),
                (1457, 467),
                (1352, 461),
            ],
            1.7,
        )
        self.water *= 1 - self.barge
        self.hull = polygon(
            (H, W),
            [
                (135, 418),
                (145, 413),
                (149, 398),
                (195, 402),
                (205, 377),
                (198, 372),
                (249, 369),
                (249, 359),
                (272, 360),
                (283, 371),
                (554, 373),
                (592, 380),
                (608, 401),
                (617, 403),
                (622, 422),
                (616, 431),
                (520, 437),
                (346, 446),
                (193, 446),
                (154, 442),
            ],
            1.1,
        )
        self.strip = np.s_[310:740, :]
        self.y, self.x = np.indices((430, W), dtype="f")
        self.y += 310
        # Taper sampling ahead of the carved profiles. This prevents even a
        # one-pixel sliver of static stone moving in a reflected column.
        dist = cv.distanceTransform((self.water > 0.96).astype("uint8"), cv.DIST_L2, 5)
        self.flow = smooth((dist[self.strip] - 4) / 6)
        self.texture = self.base[self.strip]
        self.mean = cv.GaussianBlur(self.texture, (0, 0), 6, sigmaY=2.9)
        self.traffic = Traffic()

    def draw(self, t):
        f = self.base.copy()
        self.ripples(f, t)
        self.moored(f, t)
        self.tour(f, t)
        self.traffic.draw(f, t)
        return f.clip(0, 255).round().astype("uint8")

    def ripples(self, f, t):
        x, y = self.x, self.y
        # Superposed wakes at oblique angles. The longer waves displace
        # reflected columns while small ripples break up specular paths.
        a = np.sin(0.067 * x + 0.35 * y - 3.7 * t + 0.9 * np.sin(0.104 * y + 0.8 * t))
        b = np.sin(0.101 * x - 0.48 * y + 4.27 * t + 0.47 * a)
        c = np.sin(0.031 * x + 0.19 * y - 2.14 * t + 0.71 * b)
        d = np.sin(0.061 * x - 0.13 * y - 2.8 * t + 1.25 * a)
        u = x + 1.4 * a + 1.25 * b + 3.1 * c + 1.5 * d
        v = y - 310 + 0.73 * a - 0.6 * b + 1.15 * c

        def sample(src):
            return cv.remap(
                src, u, v, cv.INTER_LINEAR, borderMode=cv.BORDER_REFLECT_101
            )

        safe = self.flow * sample(self.flow)
        warped = sample(self.texture)
        gold = smooth((warped[:, :, 0] - warped[:, :, 2] + 6) / 66)
        flicker = (3.2 + gold * 24) * (0.46 * a + 0.6 * b + 0.44 * c + 0.70 * d)
        value = warped + flicker[:, :, None] + 0.14 * (warped - self.mean)
        # Retain the base when a ray would have sampled masonry.
        f[self.strip] += safe[:, :, None] * (value - self.texture)

    def moored(self, f, t):
        # The tethered launch gently heaves within its mooring, with
        # the quay acting as a stationary occluder.
        box = np.s_[331:480, 1321:1500]
        m = cv.getRotationMatrix2D((103, 92), 0.23 * np.sin(1.97 * t), 1)
        m[:, 2] += [
            0.45 * np.sin(1.6 * t),
            1.25 * np.sin(2.41 * t) + 0.51 * np.sin(3.9 * t),
        ]
        moved = cv.warpAffine(
            self.base[box], m, (179, 149), borderMode=cv.BORDER_REPLICATE
        )
        cover = cv.dilate(self.barge[box], np.ones((5, 5), "uint8"))
        f[box] += cover[:, :, None] * (moved - f[box])

    def tour(self, f, t):
        # Project a rigid ~23 m boat. Stern reaches the edge at 5.72 s.
        # Horizontal speed and change in draft share a weak perspective term.
        scale = 0.77 / (1 - 0.0033 * t)
        stern = 319 - 55.8 * t
        if stern < -365:
            return
        y, x = np.indices((149, 710), dtype="f")
        y += 336
        roi = f[336:485, :710]
        dx = x - stern
        edge = 432 + 0.65 * t + 0.79 * np.sin(2.58 * t) + 0.37 * np.sin(4.1 * t)
        pitch = 0.0018 * np.sin(2.34 * t + 0.9)
        u = 620 + dx / scale
        v = (430 + (y - edge - pitch * dx) / scale).astype("f")
        # The wake widens and fades with distance behind the vessel.
        wet = self.water[336:485, :710]
        dy = y - (edge - 3 - 0.027 * dx)
        age = np.maximum(dx, 0) / 55.8
        phase = np.sin(0.11 * x + 0.61 * y - 4.7 * t) + 0.66 * np.sin(
            0.27 * x - 0.44 * y + 6.1 * t
        )
        wake = smooth((dx + 13) / 20) * np.exp(-age * 0.55) * smooth((350 - dx) / 95)
        crest = abs(dy + phase * 1.9) - (1 + 0.046 * dx)
        foam = np.exp(-((crest / (2.1 + age * 0.72)) ** 2)) * (0.72 + 0.25 * phase)
        foam += 0.38 * np.exp(-((dy / (3 + 2 * age)) ** 2))
        roi += wet[:, :, None] * (wake * foam)[:, :, None] * (228 - roi) * 0.83
        if stern < -18:
            return
        # Each cabin light returns along a broken vertical path beginning
        # at the moving hull. Distort only the submerged virtual image.
        waterline = 434 + 0.029 * (620 - u) + 1.9 * np.sin(0.008 * (620 - u))
        below = (v - waterline) * scale
        reflected_x = (
            u
            + phase * (3 + 0.19 * np.maximum(below, 0))
            + 5 * np.sin(0.53 * y + 4.2 * t)
        )
        reflected_y = 408 - 0.25 * below + 4 * phase
        light = cv.remap(self.cruise, reflected_x, reflected_y, cv.INTER_LINEAR)
        glint = smooth((light[:, :, 0] - 98) / 114)
        strength = (
            smooth((u - 145) / 19) * smooth((620 - u) / 16) * smooth((below + 2) / 5)
        )
        strength *= wet * np.exp(-np.maximum(below, 0) / 34)
        roi += strength[:, :, None] * (
            (light - roi) * glint[:, :, None] * 0.85 - 0.21 * roi
        )
        roll = (
            np.exp(-(((below - 1) / 5) ** 2))
            * smooth((u - 140) / 22)
            * smooth((620 - u) / 9)
        )
        roi *= 1 - 0.55 * (wet * roll)[:, :, None]
        hull = cv.remap(self.cruise, u, v, cv.INTER_LINEAR)
        alpha = cv.remap(self.hull, u, v, cv.INTER_LINEAR)
        roi += alpha[:, :, None] * (hull - roi)


class Traffic:
    def __init__(self):
        # The deck parapet hides the bottom of each car. The lamp bases
        # in front of the road occlude rooflines, headlamps and tails.
        self.y, self.x = np.indices((46, W), dtype="f")
        self.y += 227
        self.road = np.interp(
            self.x, [0, 230, 606, 970, 1336, 1556], [263, 260, 252, 251, 254, 263]
        ).astype("f")
        self.clear = smooth((self.road - self.y) / 1.65) * smooth((1556 - self.x) / 15)
        for post in (40, 146, 228, 312, 437, 616, 694, 968, 1029, 1339, 1373):
            radius = 14 if post in (616, 968, 1339) else 3
            self.clear *= smooth((abs(self.x - post) - radius) / 3)
        self.cars = []
        rng = np.random.default_rng(194)
        for direction, speed in ((1, 76), (-1, 88)):
            pos = -1470 if direction > 0 else -70
            end = 1640 if direction > 0 else 3100
            while pos < end:
                self.cars.append(
                    (
                        pos,
                        direction * speed,
                        rng.uniform(30, 44),
                        rng.uniform(0.56, 1.16),
                    )
                )
                pos += rng.choice([rng.uniform(93, 178), rng.uniform(247, 427)])

    def draw(self, frame, t):
        layer = frame[227:273]
        for start, speed, length, power in self.cars:
            anchor = start + speed * t
            lo = max(0, int(anchor) - 46)
            hi = min(W, int(anchor) + 47)
            if hi <= lo:
                continue
            sl = np.s_[:, lo:hi]
            x = (self.x[sl] - anchor) * np.sign(speed)
            y = self.road[sl] - self.y[sl] - (1.2 if speed > 0 else 0)
            cover = self.clear[sl]
            body = smooth((length * 0.52 - abs(x)) / 3) * smooth(
                (7 - y - 0.26 * np.maximum(abs(x) - 6, 0)) / 2
            )
            patch = layer[sl]
            patch += (body * cover)[:, :, None] * (power * 54 - patch) * 0.86
            for direction, color in [(1, [238, 212, 160]), (-1, [199, 31, 17])]:
                ds = ((x - direction * 0.41 * length) / 3.5) ** 2 + (
                    (y - 3.1) / 3.1
                ) ** 2
                halo = np.exp(-0.5 * ds) + 0.11 * np.exp(-0.095 * ds)
                patch += (1.32 * cover * power * halo)[:, :, None] * np.array(
                    color, "f"
                )


def build(preview=False, enhanced=False, silver=False, rail=False):
    cv.setNumThreads(3)
    if rail:
        from seine_rail import Rail

        view = Rail()
        folder = Path("SeineDRailProof" if preview else "SeineDRail")
    elif silver:
        from seine_d import Silver

        view = Silver()
        folder = Path("SeineDProof" if preview else "SeineD")
    elif enhanced:
        from seine_c import Evening

        view = Evening()
        folder = Path("SeineCProof" if preview else "SeineC")
    else:
        view = Scene()
        folder = Path("SeineProof" if preview else "SeineA")
    folder.mkdir(exist_ok=True)
    np.save(
        folder / "defocus.npy",
        cv.resize((view.depth * 255).astype("uint8"), (1920, 1080)),
    )
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1920x1080",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-c:v",
        "libx264rgb",
        "-preset",
        "veryfast",
        "-threads",
        "6",
        "-crf",
        "0",
        str(folder / "plate.mp4"),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as job:
        for i in range(6 if preview else 375):
            rgb = cv.resize(
                view.draw(i / FPS), (1920, 1080), interpolation=cv.INTER_LANCZOS4
            )
            job.stdin.write(rgb.tobytes())
        job.stdin.close()
        if job.wait():
            raise RuntimeError("Plate encoding failed")


if __name__ == "__main__":
    build(
        "--preview" in sys.argv,
        "--evening" in sys.argv,
        "--silver" in sys.argv,
        "--rail" in sys.argv,
    )
