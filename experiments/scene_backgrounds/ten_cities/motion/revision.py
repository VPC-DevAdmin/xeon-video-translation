"""Second motion pass. Distances are evaluated on the original plate grid."""

import itertools
import math
import sys

import cv2 as cv
import numpy as np

from cities import NAMES, H, View, W, blur, build, mix, poly, ramp


def rail_and_lens(name, src, previous, *, perspective=False):
    y, x = np.mgrid[:H, :W].astype("f")
    r, g, b = cv.split(src)
    # Identify the near surface before the initial depth blur. Pay attention to
    # the blue water or wet paving visible in the apertures between uprights.
    if name == "Prague":
        near = (1 - ramp(b - r, 3, 24) * ramp(b, 72, 128)) * ramp(y, 491, 498)
        near = np.maximum(near, ramp(y, 797, 805))
    elif name == "Budapest":
        near = (1 - ramp(g, 71, 113)) * ramp(y, 519, 527)
        support = (abs(y - 589) < 18) | (abs(y - 700) < 18)
        for u in (95, 437, 763, 1116, 1470):
            support |= abs(x - u) < np.where(y > 747, 50, 43)
        near = np.maximum(near * support, ramp(y, 798, 807))
    else:
        near = (1 - ramp(b - r, 7, 26)) * ramp(y, 586, 596)
        near = np.maximum(near, ramp(y, 872, 884))
        near = np.maximum(near, ramp(y, 592, 597) * (1 - ramp(y, 648, 651)))
    near = cv.morphologyEx(near, cv.MORPH_OPEN, np.ones((5, 5), "f"))
    near = cv.morphologyEx(near, cv.MORPH_CLOSE, np.ones((3, 3), "f"))
    # A compact point spread for the rail and a normalized field behind it.
    # Never reintroduce texture from the far plane into the focused rail.
    detail = blur(src, 0.98)
    toned = detail * np.float32([0.954, 0.994, 1.035])
    transition = blur(cv.dilate(near, np.ones((7, 7), "f")), 1.38)
    clear = 1 - near
    behind = blur(toned * clear[..., None], 3.1) / np.maximum(
        0.001, blur(clear, 3.1)[..., None]
    )
    focused = mix(behind, toned, transition)
    switch = (
        ramp(y, 448, 489)
        if name == "Prague"
        else ramp(y, 505, 525)
        if name == "Budapest"
        else ramp(y, 576, 594)
    )
    # Keep the softer grade wherever there is no rail. Suppress the broad
    # low-frequency silhouette left by the original optical pass.
    aperture = blur(cv.dilate(near, np.ones((19, 19), "f")), 2.0)
    near_field = mix(previous, focused, aperture)
    far = previous
    if name == "Trafalgar" and not perspective:
        # The side facade recedes leftwards. Follow its perspective rather
        # than blurring every window in the same horizontal row equally.
        wall = poly(
            [
                (478, 247),
                (563, 199),
                (815, 141),
                (1080, 0),
                (1671, 0),
                (1671, 593),
                (779, 553),
                (484, 516),
            ],
            8,
        )
        distance = np.clip((x - 486) / 1186, 0, 1)
        wall_sigma = 4.9 - 3.48 * distance**0.84
        lift = np.clip((5.3 - wall_sigma) / 3.8, 0, 1)
        # Keep the previous grade and warm window energy, restore structure
        # only where the lens resolves it. No high pass on the skyline.
        pyramid = [1.4, 2.35, 3.4, 4.35, 5.1]
        correction = np.zeros_like(src)
        a = blur(src, pyramid[0])
        for lo, hi in itertools.pairwise(pyramid):
            end = blur(src, hi)
            correction += (a - end) * (1 - ramp(wall_sigma, lo, hi))[..., None]
            a = end
        far = previous + correction * wall[..., None] * (0.57 + 0.25 * lift[..., None])
    if name == "Trafalgar":
        # The pool lip and cascade are intermediate between the rail and the column.
        pool = poly(
            [
                (0, 442),
                (85, 416),
                (110, 427),
                (175, 485),
                (186, 548),
                (450, 564),
                (458, 590),
                (0, 592),
            ],
            5,
        )
        far += pool[..., None] * 0.63 * (blur(src, 2.22) - blur(src, 3.8))
    if perspective and name == "Trafalgar":
        # Blend across the new caps before the original coping begins.
        switch = ramp(y, 579, 585)
        near_field = focused
    return mix(far, near_field, switch), near


class Practical:
    """Only already illuminated regions vary. Neighbouring fittings share a
    small amount of drift with independent time and phase for local variation."""

    def __init__(self, scene):
        self.points = []
        a = scene.raw
        stop = (
            400 if scene.name == "Prague" else 463 if scene.name == "Budapest" else 520
        )
        r, _, b = cv.split(a[:stop])
        hot = ((r > 202) & (r - b > 50)).astype("uint8")
        _, _, stats, centers = cv.connectedComponentsWithStats(hot)
        rng = np.random.default_rng(731)
        for (_, _, w, h, area), (x, y) in zip(stats[1:], centers[1:], strict=True):
            if area < 7 or area > 1400 or x < 17 or x > W - 18 or y < 17:
                continue
            if scene.street and (x < 480 and y > 470):
                continue
            if scene.name == "Budapest" and y > 308 and x > 890 and area < 11:
                continue
            i, j = int(x) - 16, int(y) - 16
            rr = np.arange(33, dtype="f")
            d = (rr + i - x) ** 2 + (rr[:, None] + j - y) ** 2
            patch = scene.base[j : j + 33, i : i + 33]
            hotmask = ramp(patch[:, :, 0] - patch[:, :, 2], 9, 62) * ramp(
                patch[:, :, 0], 105, 192
            )
            local = hotmask * np.exp(-d / (2 * 8.5**2))
            if local.max() < 0.065:
                continue
            self.points.append(
                (
                    i,
                    j,
                    local[..., None] * np.float32([1, 0.77, 0.44]),
                    rng.uniform(0, 6.28),
                    rng.uniform(0.76, 1.77),
                )
            )

    def apply(self, img, t):
        for i, j, mask, phase, hz in self.points:
            u = hz * t + phase
            gain = (
                6.4 * math.sin(u)
                + 3.4 * math.sin(2.32 * u + phase)
                + 1.6 * math.sin(4.13 * u + 1.41)
            )
            img[j : j + 33, i : i + 33] += mask * gain


def traffic(frame, t):
    # Paired apertures down the sightline. A soft disc with a wide tail,
    # clipped at the real piers. No sharp dots or painted light trails.
    lane = frame[309:454, 820:]
    y, x = np.mgrid[309:454, 820:W].astype("f")
    screen = np.ones_like(x)
    for l, r in [(976, 1020), (1084, 1114), (1400, 1477), (1594, 1649)]:
        screen *= 1 - ramp(x, l - 5, l + 5) * (1 - ramp(x, r - 5, r + 5))
    glow = np.zeros_like(lane)
    for side in (0, 1):
        color = np.float32([1, 0.87, 0.68] if not side else [1, 0.25, 0.12])
        for k, seed in enumerate([0, 58, 145, 256, 332, 431, 507, 626, 698, 817]):
            u = ((seed + side * 36) / 930 + (1 - 2 * side) * t * 0.061) % 1
            px = 841 + 861 * u / (1.69 - 0.69 * u)
            py = (
                423
                - 0.083 * (px - 841)
                + 1.65 * np.sin((px - 841) * np.pi / 790)
                - side * 5
            )
            gain = ramp(px, 864, 918) * (1 - ramp(px, 1645, 1670))
            if not gain:
                continue
            a = max(0, int(px) - 820 - 36)
            b = min(W - 820, int(px) - 820 + 37)
            sy = y[:, a:b] - py
            sx = x[:, a:b] - px
            radius = 4.7 + 2.95 * u
            offset = 1.6 + 2 * u
            pair = 0.0
            for d in (-offset, offset):
                dist = ((sx + d) ** 2 + sy**2) / (radius**2)
                pair += 0.41 * (1 - ramp(dist, 0.26, 2.3)) + 0.125 * np.exp(
                    -dist * 0.17
                )
            power = (
                (97 if not side else 73)
                * gain
                * (0.93 + 0.10 * math.sin(0.79 * t + 2.1 * k))
            )
            glow[:, a:b] += pair[..., None] * power * color
    lane += glow * (1 - lane / 285) * screen[..., None]


def pedestrians(frame, t, bridge):
    # Tiny 3/4 profile silhouettes. Distances, stride and ground speed are
    # linked. The stance foot is stationary while the other swings forward.
    if bridge:
        groups = [
            (421, 11.2, 1),
            (538, 10.1, 2),
            (692, -11.6, 2),
            (782, -9.9, 1),
            (1020, 13, 2),
            (1205, -12.0, 1),
            (1284, 11.8, 3),
            (1482, -14.3, 2),
            (1609, -10.8, 1),
            (1720, -13.5, 2),
        ]
        left, top, width, height = 364, 201, 1308, 123
        scale = 3
    else:
        groups = [
            (61, 23, 2),
            (214, 26, 1),
            (430, -20, 2),
            (642, -24, 1),
            (846, -29, 2),
            (327, 21, 1),
        ]
        left, top, width, height = 0, 437, 984, 152
        scale = 3
    canvas = np.zeros((scale * height, scale * width, 4), "f")
    coats = [
        (39, 48, 60),
        (84, 57, 54),
        (51, 53, 50),
        (120, 114, 99),
        (56, 65, 74),
        (104, 42, 45),
        (34, 45, 59),
        (76, 81, 88),
    ]
    for idx, (initial, speed, size) in enumerate(groups):
        for j in range(size):
            q = idx * 3 + j
            x = (
                initial
                + speed * t
                + (1.05 if not bridge else 0.78) * j * (29 if not bridge else 13)
                + 0.65 * math.sin(0.84 * t + q)
            )
            if x < left - 30 or x > left + width + 30:
                continue
            if bridge:
                if x < 408:
                    continue
                foot = 319 - 0.029 * (x - 400) + 0.5 * math.sin(x * 0.011)
                h = 17.2 + 5 * (x - 400) / 1272 + j * 1.2
            else:
                foot = 536 + 3.1 * (idx % 3) + j * 2.5
                h = 34 + 3.1 * (idx % 3) + 1.6 * math.cos(q * 6.7)
            direction = 1 if speed > 0 else -1
            phase = (t * abs(speed) / (0.806 * h) + q * 0.37) % 1
            bounce = 0.012 * math.cos(phase * 4 * math.pi)

            def xy(dx, dy, x=x, h=h, foot=foot, direction=direction):
                return round(scale * (x - left + direction * dx * h)), round(
                    scale * (foot - top - dy * h)
                )

            def line(a, b, c, thick, h=h, xy=xy):
                cv.line(
                    canvas,
                    xy(*a),
                    xy(*b),
                    (*c, 1),
                    max(1, round(scale * thick * h)),
                    cv.LINE_AA,
                )

            leg = (36, 40, 49)
            coat = coats[(idx + j * 3) % len(coats)]
            for s in (0, 0.5):
                u = (phase + s) % 1
                k = max(0, (u - 0.5) * 2)
                stride = 0.2015 - 0.806 * u + 0.806 * (k * k * (3 - 2 * k))
                ankle = (stride, 0.035 + 0.085 * math.sin(k * math.pi))
                knee = (stride * 0.52 + 0.10 * math.sin(k * math.pi), 0.247 + bounce)
                line((0, 0.49 + bounce), knee, leg, 0.079)
                line(knee, ankle, leg, 0.062)
                line(ankle, (stride + 0.07, ankle[1]), leg, 0.05)
            line((0.008, 0.454 + bounce), (0.025, 0.759 + bounce), coat, 0.188)
            line((0.024, 0.75 + bounce), (0.042, 0.874 + bounce), coat, 0.113)
            line((0.045, 0.874 + bounce), (0.053, 0.928 + bounce), (49, 44, 45), 0.128)
            arm = -0.14 * math.cos(phase * 2 * math.pi)
            line((0.02, 0.769 + bounce), (arm * 0.64, 0.605 + bounce), coat, 0.069)
            line(
                (arm * 0.64, 0.605 + bounce), (arm + 0.051, 0.48 + bounce), coat, 0.062
            )
    layer = cv.resize(canvas, (width, height), interpolation=cv.INTER_AREA)
    y, x = np.mgrid[top : top + height, left : left + width].astype("f")
    if bridge:
        cover = 1 - ramp(y, 310 - 0.029 * (x - 400) - 2, 310 - 0.029 * (x - 400) + 1)
        for p in [546, 708, 874, 1042, 1216, 1414, 1592]:
            cover *= ramp(abs(x - p), 5, 10)
        layer *= cover[:, :, None]
        sigma = 2.8
    else:
        # Weak broken reflections on the damp square, confined to the paving.
        water = cv.remap(
            layer, x - left, 2 * 540 - y - top + np.sin(0.95 * y) * 2, cv.INTER_LINEAR
        )
        water *= (0.30 * ramp(y, 541, 549) * (1 - ramp(y, 550, 578)))[..., None]
        layer += water
        cover = 1 - ramp(y, 550, 555)
        cover *= 1 - (1 - ramp(x, 169, 184)) * ramp(y, 484, 504)
        for p in (543, 696):
            cover *= ramp(abs(x - p), 6, 11)
        layer *= cover[..., None]
        sigma = 3.2
    layer = blur(layer, sigma)
    region = frame[top : top + height, left : left + width]
    region[:] = region * (1 - layer[:, :, 3:]) + layer[:, :, :3]


class Second(View):
    hull_scale = 1.0

    def __init__(self, name, dry=False):
        super().__init__(name, dry)
        base = cv.imread(name + "-static.png")[:, :, ::-1].astype("f")
        self.base, near = rail_and_lens(
            name, base, self.base, perspective=self.lens is not None
        )
        if not self.street:
            self.strip = self.base[388:806].copy()
            self.m *= 1 - blur(cv.dilate(near[388:806], np.ones((9, 9), "f")), 1.7)
        self.light = Practical(self)
        if self.street and not dry and self.register is None:
            # Stabilize the pump pressure. The original jet remains present
            # even when a Wan take momentarily loses the plume.
            for take in self.takes:
                for i in range(len(take)):
                    band = take[max(0, i - 2) : i + 3]
                    take[i] = 0.49 * take[i] + 0.51 * np.mean(band, axis=0)

    deck = staticmethod(traffic)

    def launch_water(self, movement, flicker, wave, u, v, along, dist, scale):

        bow = along + 93 * scale
        stern = along - 87 * scale
        g = wave * 1.25
        front = ramp(bow, -18, 2) * (1 - ramp(bow, 8, 178))
        side = dist - 0.091 * bow
        # Water piles up at the stem, peels away and breaks into foam.
        spray = np.exp(-(((side - 1.05 * g) / 3.25) ** 2)) * front
        ripple = np.exp(-(((side - 6.2 - 0.76 * g) / 2.45) ** 2)) * front
        wash = ramp(stern, -13, 8) * (1 - ramp(stern, 26, 284))
        wake = (
            np.exp(
                -(
                    ((dist - 0.061 * stern - g) / (3.45 + 0.024 * stern.clip(0, 250)))
                    ** 2
                )
            )
            * wash
        )
        crest = np.exp(-(((dist - 0.139 * stern - 1.1 * g) / 3.4) ** 2)) * wash
        window = 0.38 + 0.34 * np.cos(0.32 * (along - 1.9 * g) + v) + 0.17 * u
        shadow = (
            ramp(bow, -14, 14)
            * (1 - ramp(stern, -9, 25))
            * ramp(dist, -3, 2)
            * (1 - ramp(dist + g, 4, 24))
        )
        surface = movement + flicker[..., None]
        surface += (
            spray * (76 + 13 * v)
            + ripple * 24
            + wake * (38 + 15 * u + 10 * v)
            + crest * (29 + 12 * v)
        )[..., None]
        surface += shadow[..., None] * (
            window[..., None] * np.float32([75, 39, 9]) - 36
        )
        return surface

    def navigation(self, frame, t, movement, flicker, wave, u, v):
        if self.buda:
            super().navigation(frame, t, movement, flicker, wave, u, v)
        else:
            # Bow left. A shallow turn changes heading and projected speed,
            # with continuous pitch and heave in the wake of passing waves.
            cx = 1473 - 34.5 * t - 1.6 * (t - 4.1 * math.sin(t / 4.1))
            heave = 1.04 * math.sin(2.42 * t) + 0.55 * math.sin(3.75 * t + 0.78)
            level = 442 + 0.58 * t + 1.4 * math.sin(0.57 * t) + heave
            theta = 0.39 * math.sin(2.42 * t - 0.83) + 0.18 * math.sin(4.1 * t + 0.3)
            scale = self.hull_scale * (1 + 0.0017 * t)
            heading = theta * np.pi / 180
            along = self.x - cx
            dist = self.y - level + heading * along
            surface = self.launch_water(
                movement, flicker, wave, u, v, along, dist, scale
            )
            frame[388:806] += self.surface(surface, 1.96)
            # Rigid hull pose with a moving, irregular waterline. Render
            # premultiplied to keep sky pixels out of the hull silhouette.
            sw = 259 if self.hull_scale == 1 else 311
            x0 = int(cx) - sw // 2
            y0 = int(level) - 76
            m = cv.getRotationMatrix2D((105, 54), theta, scale)
            m[:, 2] += [cx - x0 - 105, level - y0 - 54]
            cabin = cv.warpAffine(self.sprite, m, (sw, 100))
            y, x = np.mgrid[y0 : y0 + 100, x0 : x0 + sw].astype("f")
            limit = (
                level
                - 0.8
                - heading * (x - cx)
                + 1.04 * np.sin(0.20 * x + 4.05 * t)
                + 0.45 * np.cos(0.33 * x - 6.1 * t)
            )
            cabin *= (1 - ramp(y, limit - 1.6, limit + 1.3))[..., None]
            cabin = blur(cabin, 2.67)
            dst = frame[y0 : y0 + 100, x0 : x0 + sw]
            dst[:] = dst * (1 - cabin[:, :, 3:]) + cabin[:, :, :3]
            pedestrians(frame, t, True)
        self.light.apply(frame, t)

    def square(self, frame, t, f):
        # Maintain the pressure silhouette with a fixed stem and a steady
        # rim. Wan drives fine scatter, spray highlights and falling curtains.
        super().square(frame, t, None)
        if f is not None:
            water = cv.resize(f, (310, 310), interpolation=cv.INTER_AREA)
            y, x = np.mgrid[314:624, :310].astype("f")
            jet = 1 - ramp(y, 483, 506)
            spray = water / (1 + abs(water) / 26) * (1.15 - 0.78 * jet)
            a = np.sin(0.75 * x + 0.18 * y - 12.7 * t)
            b = np.sin(0.63 * x - 0.34 * y + 15.3 * t)
            sheet = (
                ramp(y, 499, 511) * (1 - ramp(y, 551, 563)) * ramp(abs(x - 88), 37, 56)
            )
            plume = (1 - ramp(abs(x - 89), 9, 18)) * ramp(y, 433, 459) * jet
            spray += sheet * (a * 7 + b * 5) + plume * (5 * a + 4 * b)
            frame[314:624, :310] += blur(spray * self.spray, 1.65)[:, :, None]
        pedestrians(frame, t, False)
        self.light.apply(frame, t)


if __name__ == "__main__":
    for city in sys.argv[1:]:
        if city in NAMES:
            build(city, "--proof" in sys.argv, factory=Second)
