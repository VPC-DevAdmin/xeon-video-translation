"""Pre-lens dusk illumination and moving radiance on the 10C deck."""

import cv2 as cv
import numpy as np

from cities import H, W, blur, ramp
from danube_v14 import collar_correction
from korzo_camera import PLACEMENTS, sample
from korzo_v10 import LENSES, foreground
from wan10_city import SIGMA, SingleCamera, correction, geography

TRIALS11 = {
    "T": "traffic",
    "A": "ambient",
    "B": "cool fill",
    "C": "practicals",
    "D": "promenade",
    "Mix": "ABCD",
}
# The x knots follow the row of permanent lamps, not the sloping chain.
AX = [838, 883, 955, 1045, 1170, 1260, 1356, 1470, 1672]
AY = [427, 421, 409, 400, 390, 384, 380, 377, 375]
TOP, LEFT, END = 308, 800, 455


def response(a):
    v = 255 * np.maximum(a, 0) ** (1 / 2.2)
    return np.minimum(v, 224) + 30 * (1 - np.exp(-np.maximum(v - 224, 0) / 30))


def road(x):
    return np.interp(x, AX, AY)


def dusk(a, flags):
    # A single multiplicative illumination field, with emissive sources and
    # floodlit stone separated from the light of the sky.
    x, y, bridge, _, _ = geography()
    rgb = cv.resize(a, (W, len(y)), interpolation=cv.INTER_AREA)
    r, g, b = cv.split(rgb)
    level = 0.213 * r + 0.715 * g + 0.072 * b
    lamp = ramp(r - b, 0.06, 0.34) * ramp(r, 0.23, 0.89)
    stone = bridge * ramp(r - b, 0.018, 0.14) * ramp(level, 0.16, 0.44)
    sky = (1 - ramp(y, 62, 168)) * ramp(level, 0.22, 0.41) * ramp(b - r, 0.018, 0.105)
    keep = np.maximum.reduce([lamp, stone * 0.97, sky * 0.96])
    ambient = 1 - keep
    gain = np.ones_like(rgb)
    if "A" in flags:
        gain *= np.exp2(-0.35 * ambient)[..., None]
    if "B" in flags:
        cool = ambient * (1 - 0.66 * bridge) + 0.26 * sky
        gain += cool[..., None] * np.float32([-0.086, 0.002, 0.087])
    if "C" in flags:
        # Keep lit rooms below the bulbs. Most of the gain belongs to
        # stone washed by floodlights, not the already bright cores.
        room = (1 - ramp(x, 642, 811)) * (1 - ramp(y, 198, 275))
        practical = stone * 0.115 + lamp * (0.23 - 0.31 * room) * (
            1 - 0.82 * ramp(level, 0.65, 1.6)
        )
        gain += practical[..., None] * np.float32([1, 0.84, 0.58])
    return a * cv.resize(gain, (a.shape[1], a.shape[0]))


def taxi(frame, cx, side, i, grid):
    # Orthographic local projection of an obliquely viewed car. The varying
    # scale and centre trajectory share the same perspective denominator.
    z = (cx - 841) / 861
    s = 6.9 + 4.75 * z
    direction = 1 if side == 0 else -1
    cy = road(cx) - 1.3 - 3.1 * side
    slope = (road(cx + 12) - road(cx - 12)) / 24
    length = (4.33, 4.62, 4.46)[i % 3] / 2
    roof = (1.48, 1.54, 1.61)[i % 3]

    def point(q, w, h):
        dx = s * (0.69 * q + 0.72 * w)
        return (
            (cx + dx - LEFT) * 2,
            (cy + slope * dx - s * h + 0.06 * s * w - TOP) * 2,
        )

    def facet(coords, tone):
        vertices = np.array([point(*v) for v in coords])
        cv.fillConvexPoly(frame, np.int32(np.rint(vertices * 16)), tone, shift=4)

    # Surface colors are linear, under the existing blue-hour illumination.
    body = [(0.34, 0.206, 0.047), (0.30, 0.173, 0.038), (0.39, 0.226, 0.043)][i % 3]
    dark = (0.034, 0.044, 0.059)
    roof_light = (0.46, 0.326, 0.133)
    l = length
    facet(
        [
            (-l, -0.9, 0.2),
            (l, -0.9, 0.2),
            (l, -0.9, 0.78),
            (l - 1, -0.9, 0.88),
            (-l + 0.6, -0.9, 0.92),
            (-l, -0.9, 0.7),
        ],
        body,
    )
    facet(
        [(l, -0.9, 0.16), (l, 0.9, 0.16), (l, 0.9, 0.76), (l, -0.9, 0.78)],
        (0.185, 0.112, 0.035),
    )
    facet(
        [(1, -0.9, 0.89), (l, -0.9, 0.78), (l, 0.9, 0.76), (1, 0.9, 0.89)], roof_light
    )
    facet(
        [
            (-l + 0.36, -0.9, 0.79),
            (-1, -0.69, roof),
            (0.52, -0.69, roof),
            (1.29, -0.9, 0.8),
        ],
        dark,
    )
    facet(
        [
            (0.52, -0.69, roof),
            (0.52, 0.69, roof),
            (1.29, 0.9, 0.83),
            (1.29, -0.9, 0.83),
        ],
        (0.08, 0.106, 0.14) if not side else (0.029, 0.032, 0.044),
    )
    facet(
        [(-1, -0.69, roof), (0.52, -0.69, roof), (0.52, 0.69, roof), (-1, 0.69, roof)],
        roof_light,
    )
    facet(
        [
            (-0.51, -0.21, roof),
            (0.13, -0.21, roof),
            (0.13, -0.21, roof + 0.13),
            (-0.51, -0.21, roof + 0.13),
        ],
        (0.65, 0.46, 0.17),
    )
    # The pair faces the viewer on both carriageways. Only the rear pair
    # is red. At long distance the common lens can merge the two naturally.
    power = np.float32([5.8, 5.15, 4.25] if not side else [3.72, 0.115, 0.034])
    x, y = grid
    for w in (-0.73, 0.73):
        u, v = point(l, w, 0.69 if not side else 0.77)
        a, b = max(0, int(u) - 14), min(frame.shape[1], int(u) + 15)
        t, r = max(0, int(v) - 10), min(frame.shape[0], int(v) + 11)
        if a >= b or r <= t:
            continue
        roi = np.s_[t:r, a:b]
        # Include shutter travel, with no post-lens glow sprites.
        d = ((x[roi] - u + direction * 0.26) / (0.235 * s)) ** 2 + (
            (y[roi] - v) / (0.143 * s)
        ) ** 2
        frame[roi] += np.exp(-0.5 * d)[..., None] * power


class Traffic:
    def __init__(self, source, focus):
        box = np.s_[2 * TOP : 2 * END, 2 * LEFT :]
        self.src = source[box].copy()
        self.focus = focus[box].copy()
        self.fixed = response(
            cv.resize(self.focus, (W - LEFT, END - TOP), interpolation=cv.INTER_AREA)
        )
        y, x = np.indices(self.src.shape[:2], dtype="f")
        self.grid = x, y
        x, y = x * 0.5 + LEFT, y * 0.5 + TOP
        # Piers, posts, lamps and cables in front of the road. Use the
        # source for the permanent lamps, including through each portal.
        mask = (1 - ramp(y - road(x), -5.4, -1.5)) * ramp(x, 849, 913)
        for l, r in [
            (943, 971),
            (973, 1019),
            (1069, 1112),
            (1356, 1410),
            (1404, 1497),
            (1579, 1642),
        ]:
            mask *= 1 - ramp(x, l - 1, l + 1) * (1 - ramp(x, r - 1, r + 1))
        for pole in (
            949,
            1003,
            1042,
            1076,
            1144,
            1190,
            1234,
            1306,
            1379,
            1425,
            1512,
            1644,
        ):
            mask *= ramp(abs(x - pole), 0.72, 1.7)
        mask *= 1 - ramp(self.src[..., 0], 0.57, 1.06)
        self.mask = mask.astype("f")[..., None]
        self.n = 0
        self.log = []

    def change(self, n):
        self.n += 1
        raw = self.src.copy()
        # Constant ground speeds, an irregular, sparse 15-second sample.
        # World endpoints are offscreen or concealed. No in-frame wrapping.
        for side, starts, speed in [
            (1, [-15.2, -7.3, -1.3, 4.6, 11.1], -0.052),
            (0, [-19.7, -13.4, -8.6, -2.4, 4.2, 11.6], 0.047),
        ]:
            for i, t0 in enumerate(starts):
                u = (n / 24 - t0) * speed + side * 1.065
                if not -0.02 < u < 1.06:
                    continue
                cx = 841 + 861 * u / (1.69 - 0.69 * u)
                self.log.append([n, side, i, u, cx, road(cx)])
                taxi(raw, cx, side, i, self.grid)
        # Lens linearity: F(city + change) = F(city) + F(change).
        # This filters only the signed change in incident radiance.
        diff = blur((raw - self.src) * self.mask, 2 * SIGMA)
        new = cv.resize(
            self.focus + diff, (W - LEFT, END - TOP), interpolation=cv.INTER_AREA
        )
        return response(new) - self.fixed


def empty_deck(path):
    # 08Mix is lossless with a locked camera, positive traffic emission and
    # stationary masonry. Recover the unlit sample for each channel.
    reader = cv.VideoCapture(str(path))
    minimum = np.full((152, 1000, 3), 255, np.uint8)
    for j in range(375):
        assert reader.grab()
        if j % 9 == 0:
            ok, img = reader.retrieve()
            assert ok
            np.minimum(minimum, img[364:516, 920:, ::-1], out=minimum)
    reader.release()
    return minimum


class Dusk(SingleCamera):
    def __init__(self, key, parent):
        self.flags = "ABCD" if key == "Mix" else key
        self.key = key
        self.calls = 0
        self.j, self.last = 0, -1

        def expose(a):
            self.calls += 1
            assert self.calls == 1
            src = dusk(a, self.flags)
            focused = blur(src, 2 * SIGMA)
            self.traffic = Traffic(src, focused)
            return focused

        self.delta = correction("C", expose)
        self.empty = empty_deck(parent)
        self.reader = cv.VideoCapture(str(parent))
        assert int(self.reader.get(cv.CAP_PROP_FRAME_COUNT)) == 375
        op = LENSES["V11C"]
        fg = foreground(op) + collar_correction(op)
        y, x = np.indices((H, W), dtype="f")
        self.maps = PLACEMENTS[op.close].maps(x, y)[2]
        self.trans = 1 - fg[..., 3:]
        # A premultiplied change in irradiance preserves soft post edges.
        self.front = 0
        if "D" in self.flags:
            self.front = (
                cv.resize(
                    fg[..., :3] * np.float32([-0.122, -0.091, -0.070]),
                    (1920, 1080),
                    interpolation=cv.INTER_CUBIC,
                )
                .round()
                .astype(np.int16)
            )
        # Reflected lamps already follow the current in the locked plate.
        # Keep shoreline and projecting piers out of the river receiver.
        water = 1 - geography()[-1]
        self.water = cv.resize(
            sample(
                np.pad(water, ((0, H - len(water)), (0, 0)), constant_values=1),
                self.maps,
            )
            * self.trans[..., 0],
            (1920, 1080),
        )[544:832].clip(0, 1)

    def draw(self, n):
        assert n == self.last + 1
        self.last = n
        while int((self.j + 0.5) * 24 / 25) < n:
            assert self.reader.grab()
            self.j += 1
        ok, img = self.reader.read()
        assert ok and int((self.j + 0.5) * 24 / 25) == n
        self.j += 1
        a = img[:, :, ::-1].copy()
        a[364:516, 920:] = self.empty
        a[:625] = (a[:625] + self.delta[:625]).clip(0, 255)
        delta = np.zeros((H, W, 3), "f")
        delta[TOP:END, LEFT:] = self.traffic.change(n)
        field = sample(delta, self.maps) * self.trans
        add = cv.resize(field, (1920, 1080), interpolation=cv.INTER_CUBIC)[
            364:516, 920:
        ]
        lane = a[364:516, 920:]
        lane[:] = np.rint(lane + add).clip(0, 255)
        if "C" in self.flags or "A" in self.flags or "B" in self.flags:
            river = a[544:832]
            warm = ramp(river[..., 0].astype("f") - river[..., 2], -1, 57)
            gain = np.zeros_like(river, dtype="f")
            if "C" in self.flags:
                gain += warm[..., None] * np.float32([0.117, 0.082, 0.005])
            if "A" in self.flags:
                gain -= 0.046 * (1 - warm[..., None])
            if "B" in self.flags:
                gain += (1 - warm[..., None]) * np.float32([-0.026, 0, 0.018])
            river[:] = np.rint(river * (1 + gain * self.water[..., None])).clip(0, 255)
        if "D" in self.flags:
            a = (a + self.front).clip(0, 255).astype("uint8")
        if n == 359:
            self.reader.release()
            np.savetxt(
                "traffic.csv",
                self.traffic.log,
                delimiter=",",
                header="frame,lane,car,ground,centre_x,deck_y",
            )
        return a
