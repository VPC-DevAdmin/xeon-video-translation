"""Line 2 northbound. All distances are metres. Camera uses the V11C yaw."""

import math

import cv2 as cv
import numpy as np

from cities import blur, ramp
from korzo_camera import PLACEMENTS, sample
from korzo_v9 import source_layers
from korzo_v9b import ironwork
from korzo_v10 import LENSES

F = 1920 * 32 / 36
H = 443 * 1080 / 941
SIN, COS = math.sin(math.radians(7)), math.cos(math.radians(7))
# The heads of the closer pair of rails at image centre. Solve their
# depths using gauge measured normal to the track, not along the view.
GAUGE = 1.435
D = GAUGE / 2 / COS * (909 + 848 - 2 * H) / (909 - 848)
EYE = (909 - H) * (D - GAUGE / 2 / COS) / F
SPEED = 4.65
LENGTH = 26.0
SIDE = -1.15
WIRE = 5.8  # BKV design guidance table 10.3
# The second alignment is inferred separately. The rear rail heads are
# inconsistent with exact gauge under the V11C camera. Fit their midpoint.
FAR_OFFSET = (F * EYE / ((716 + 771) / 2 - H) - D) * COS


def overhead():
    # Resolve the contact line at 4x, then integrate the same lens as the
    # track. The collector runs on the near contact above the image.
    scale = 4
    coverage = np.zeros((128 * scale, 1920 * scale), "uint8")

    def stroke(points, mm):
        xy = np.float32([project(*p) for p in points])
        width = max(1, round(F / (D + points[0][2]) * scale * mm * 0.001))
        cv.polylines(
            coverage,
            [np.rint(scale * xy).astype("int32")],
            False,
            255,
            width,
            cv.LINE_AA,
        )

    support = 5.15
    for lateral in (0, FAR_OFFSET):
        line = []
        for t in np.linspace(-10, 11, 101):
            span = (t - support) % 31 / 31
            line.append((t, WIRE - 0.055 * 4 * span * (1 - span), lateral))
        stroke(line, 10)
    # Transverse suspension rises to the offscreen anchor. A short hanger
    # registers the return wire above its track. No invented mast on the curb.
    v = FAR_OFFSET
    stroke([(support, 6.21, 0), (support, 5.99, v), (support, 7.08, v + 2.9)], 8)
    stroke([(support, 5.99, v), (support, WIRE, v)], 12)
    stroke([(support - 0.038, WIRE + 0.01, v), (support + 0.038, WIRE + 0.01, v)], 29)
    stroke([(support, 5.99, v), (support, 6.046, v + 0.15)], 23)
    a = cv.resize(coverage, (1920, 128), interpolation=cv.INTER_AREA).astype("f") / 255
    return blur(a, 2.85)[..., None]


def project(u, h, v=0.0):
    depth = D + SIN * u + COS * v
    return (960 + F * (COS * u - SIN * v) / depth, H + F * (EYE - h) / depth)


def along(x, v):
    q = (x - 960) / F
    return (q * (D + COS * v) + v * SIN) / (COS - q * SIN)


LEFT = min(along(0, b) for b in (-1.15, 1.15))
RIGHT = max(along(1920, b) for b in (-1.15, 1.15))
ENTRY = {"A": 3.0, "B": 3.35 - (RIGHT - LEFT + LENGTH) / SPEED, "C": 10.5}


def front(k, t):
    return LEFT + SPEED * (t - ENTRY[k])


def foreground():
    # Same iron and finial boundaries as the original V10 insert. Recover
    # its premultiplied color so that blurred silhouettes don't leak sky.
    rgb, alpha, y, x, post = source_layers()
    bars = (abs(y - 597) <= 13) | (abs(y - 719) <= 11)
    width = np.interp(
        y[:, 0],
        [
            484,
            490,
            497,
            505,
            517,
            522,
            525,
            536,
            541,
            546,
            549,
            556,
            558,
            565,
            566,
            573,
        ],
        [3, 10, 15, 19, 23, 23, 26, 22, 16, 17, 22, 20, 19, 31, 35, 34],
        left=-1,
        right=1672,
    )[:, None]
    a = (
        alpha
        * np.maximum(ironwork(y, x, post), bars)
        * np.clip(width + 0.5 - post, 0, 1).astype("f")
    )
    # Match V14's collar repair.
    a[619:647, 1505:1514] *= 1 - ramp(
        (rgb[619:647, 1505:1514] @ np.float32([0.21, 0.72, 0.07])), 53, 102
    )
    p = PLACEMENTS["V11C"].maps(x, y)[0]
    fg = blur(sample(np.dstack((rgb * a[..., None], a)), p), LENSES["V11C"].iron)
    fg = cv.resize(fg, (1920, 1080), interpolation=cv.INTER_CUBIC)
    fg[..., 3] = fg[..., 3].clip(0, 1)
    return fg


def block(frame, fg):
    b = frame.copy()
    for height, base, color in [(3.1, 0.42, (138, 103, 49)), (2.9, 1.49, (83, 87, 91))]:
        cv.fillConvexPoly(
            b,
            np.int32(
                [
                    project(x, y, SIDE)
                    for x, y in [(-7, height), (7, height), (7, base), (-7, base)]
                ]
            ),
            color,
        )
    for x in (-3, -1.2, 2, 3.8):
        a, b0 = project(x, 0.335, -GAUGE / 2)
        cv.circle(
            b,
            (round(a), round(b0)),
            round(project(x, 0, -GAUGE / 2)[1] - b0),
            (29, 30, 33),
            -1,
        )
    mask = (b != frame).any(2)[..., None]
    b = np.where(mask, b * (1 - fg[..., 3:]) + fg[..., :3], frame)
    b = frame + (b - frame) * (np.arange(1080)[:, None, None] < 936)
    return np.uint8(b.clip(0, 255))


# Texture coordinates for the three original elevations. Body ends are
# modelled separately. Wheelsets are projected on the actual gauge planes.
BAYS = [
    (26, 29, 1211, 383, 0.0, 8.92),
    (6, 442, 1249, 796, 8.92, 17.08),
    (7, 858, 1230, 1212, 17.08, 26.0),
]


def materials():
    sheet = cv.imread("line2_atlas.png")[:, :, ::-1]
    assert sheet.shape == (1254, 1254, 3)
    tiles = []
    lamps = []
    for i, (x, y, r, b, u, v) in enumerate(BAYS):
        tile = sheet[y:b, x:r].copy().astype("f")
        h, w = tile.shape[:2]
        yy, xx = np.indices((h, w))
        # Map the lit portion of the actual cabin windows to source segments.
        emissive = (tile[53:85, :, 0] > 191) & (
            tile[53:85, :, 0] - tile[53:85, :, 2] > 24
        )
        power = emissive.mean(0)
        for a in range(0, w, 15):
            val = power[a : a + 15].mean()
            if val > 0.045:
                lamps.append((u + (a + 7.5) * (v - u) / w, val))
        # Overcast sky on enamel. Preserve yellow paint and the richer
        # interior chroma while bringing the fluorescent strips below white.
        glow = (
            ramp(tile[..., 0], 182, 235)
            * ramp(tile[..., 0] - tile[..., 2], 30, 72)
            * (yy < 130)
        )
        base = tile * np.float32([0.645, 0.698, 0.766]) + np.float32([6, 8, 11])
        sky = (1 - ramp(yy.astype("f"), 118, 234)) * (1 - ramp(tile[..., 0], 69, 154))
        base += sky[..., None] * np.float32([9, 12, 16])
        base += glow[..., None] * np.float32([40, 9, -6])
        base += blur(glow.astype("f"), 8)[..., None] * np.float32([30, 18, 6])
        matte = np.ones((h, w), "f")
        if i == 0:
            matte *= xx > np.interp(
                yy, [0, 11, 41, 200, 220, 354], [64, 40, 47, 9, 3, 0]
            )
        if i == 2:
            matte *= xx < w - np.interp(
                yy, [0, 11, 45, 204, 220, 354], [77, 43, 38, 12, 2, 0]
            )
        tiles.append(np.dstack((base * matte[..., None], matte)))
    return tiles, np.array(lamps, dtype="f")


def quad(patch, tex, corners):
    pts = np.float32(corners)
    lo = np.maximum(np.floor(pts.min(0)).astype(int) - 1, 0)
    hi = np.minimum(np.ceil(pts.max(0)).astype(int) + 2, [1920, 1080])
    if (hi <= lo).any():
        return
    x, y = lo
    w, h = hi - lo
    sh, sw = tex.shape[:2]
    mat = cv.getPerspectiveTransform(
        np.float32([[0, 0], [sw, 0], [sw, sh], [0, sh]]), pts - lo.astype("f")
    )
    layer = cv.warpPerspective(
        tex, mat, (int(w), int(h)), borderMode=cv.BORDER_CONSTANT
    )
    target = patch[y : y + h, x : x + w]
    target *= 1 - layer[..., 3:]
    target += layer


def end_face(rear):
    # Vertical cab face with inset glazing, trim, headlamp and tail lamps.
    y, x = np.indices((530, 460), dtype="f")
    f = np.zeros((530, 460, 4), "f")
    f[:] = (128, 92, 42, 1)
    f[:282] = (132, 130, 122, 1)
    f[:43] = (72, 75, 80, 1)
    for a, b, c in [
        (53, 257, (25, 30, 34, 1)),
        (430, 444, (75, 72, 65, 1)),
        (482, 525, (29, 32, 34, 1)),
    ]:
        cv.rectangle(f, (10, a), (449, b), c, -1)
    f[64:246, 23:436, :3] = (
        np.float32([45, 54, 65]) + (245 - y[64:246, 23:436, None]) * 0.115
    )
    cv.line(f, (180, 241), (280, 134), (23, 25, 26, 1), 5)
    cv.line(f, (265, 226), (289, 80), (23, 25, 26, 1), 4)
    cv.rectangle(f, (155, 10), (280, 71), (45, 42, 39, 1), -1)
    glyph = f.astype("uint8")
    cv.putText(
        glyph, "2", (195, 61), cv.FONT_HERSHEY_SIMPLEX, 1.65, (235, 192, 119, 1), 4
    )
    f[:] = glyph
    f[..., 3] = 1
    for px in [54, 405]:
        cv.circle(f, (px, 308), 14, (40, 35, 35, 1), -1)
        cv.circle(f, (px, 308), 10, (214, 58, 26, 1) if rear else (97, 39, 25, 1), -1)
    cv.circle(f, (230, 393), 35, (43, 43, 42, 1), -1)
    cv.circle(f, (230, 393), 27, (59, 59, 53, 1) if rear else (239, 213, 175, 1), -1)
    f[..., :3] *= (1 - 0.24 * ((x - 230) / 230) ** 4)[..., None]
    return f


class Tram:
    def __init__(self):
        self.fg = foreground()
        self.cable = overhead()
        self.tiles, self.sources = materials()
        self.ends = [end_face(False), end_face(True)]
        self.x = np.arange(1920, dtype="f")
        self.y = np.arange(1080, dtype="f")[:, None]
        self.road = along(self.x, -GAUGE / 2)
        self.grade = project(self.road, 0, -GAUGE / 2)[1]
        self.ground = ramp(self.y - self.grade, -69, -15) * (
            1 - ramp(self.y - self.grade, 8, 25)
        )
        self.edge = 1 - ramp(
            self.y - (H + (938 - H) * (1 - (self.x - 960) * SIN / (COS * F))), -4, 1
        )

    def lighting(self, nose):
        # World-space integration over just the illuminated tubes. Diffuse
        # lobes at the two lateral edges of the subject, glossier on iron.
        p, w = self.sources.T
        u = p + nose - LENGTH

        def irradiance(at, width, direction=0):
            d = (u[None, :] - np.atleast_1d(at)[:, None]) / width
            gain = np.exp(-0.5 * d * d) * (1 + direction * 0.78 * np.tanh(d))
            return (gain @ w) / (width * 4.5)

        coords = np.linspace(-3, 3, 321)
        metal = irradiance(coords, 0.82)
        rail = np.interp(along(self.x, 3.32 - D), coords, metal).astype("f")
        # A broad ambient term as the entire carriage intercepts sky.
        sky = ramp(nose, -5, 2) * (1 - ramp(nose - 26, -2, 5))
        return np.array(
            [irradiance(-0.25, 3.1, -1)[0], irradiance(0.25, 3.1, 1)[0], sky], dtype="f"
        ), rail

    def plate(self, plate, nose):
        plate = plate.copy()
        sky = plate[:128]
        sky[:] = np.rint(sky + self.cable * (np.float32([36, 39, 44]) - sky)).astype(
            "uint8"
        )
        if nose < LEFT - 0.5 or nose - LENGTH > RIGHT + 0.5:
            return plate
        rear = nose - LENGTH
        layer = np.zeros((1080, 1920, 4), "f")

        def line(a, b, c, t):
            cv.line(
                layer,
                tuple(np.rint(a).astype(int)),
                tuple(np.rint(b).astype(int)),
                (*c, 1),
                t,
            )

        def slab(a, b, lo, hi, v, color):
            cv.fillConvexPoly(
                layer,
                np.int32(
                    [project(x, h, v) for x, h in [(a, lo), (b, lo), (b, hi), (a, hi)]]
                ),
                (*color, 1),
            )

        # Recessed equipment boxes and bogies under the sill.
        slab(rear + 0.14, nose - 0.14, 0.25, 0.73, 0.38, (29, 31, 34))
        slab(rear + 0.35, nose - 0.35, 0.32, 0.65, -0.63, (35, 38, 42))
        for pivot in (4, 10, 16, 22):
            z = rear + pivot
            for u in [z - 0.9, z + 0.9]:
                for v in [GAUGE / 2, -GAUGE / 2]:
                    x, y = project(u, 0.335, v)
                    radius = project(u, 0, v)[1] - y
                    for size, c in [
                        (1, (29, 29, 32)),
                        (0.94, (52, 53, 54)),
                        (0.87, (28, 29, 32)),
                        (0.47, (40, 41, 43)),
                        (0.25, (49, 49, 48)),
                    ]:
                        cv.circle(
                            layer,
                            (round(x), round(y)),
                            round(size * radius),
                            (*c, 1),
                            -1,
                        )
            slab(z - 1.16, z + 1.16, 0.25, 0.53, -0.83, (34, 35, 37))
            for u in [z - 0.9, z + 0.9]:
                slab(u - 0.13, u + 0.13, 0.21, 0.43, -0.86, (44, 44, 43))
        # End planes are only visible from outside the longitudinal extent.
        for j, (u, sign) in enumerate([(nose, 1), (rear, -1)]):
            if (u + D * SIN) * sign < 0:
                quad(
                    layer,
                    self.ends[j],
                    [
                        project(u - sign * du, h, v)
                        for du, h, v in [
                            (0.31, 3.09, -1.13),
                            (0.31, 3.09, 1.13),
                            (0, 0.43, 1.13),
                            (0, 0.43, -1.13),
                        ]
                    ],
                )
        # The contact point is above this camera's crop. Preserve the
        # pantograph's actual contact height instead of adding a low wire.
        pivot = rear + 18.65
        for v in (-0.36, 0.36):
            line(
                project(pivot, 3.17, v),
                project(pivot - 1.23, 4.29, v),
                (64, 43, 36),
                10,
            )
            line(
                project(pivot - 1.23, 4.29, v),
                project(pivot + 0.04, WIRE, v),
                (80, 50, 40),
                7,
            )
        for a, b in [(1.6, 5.1), (8.3, 10.4), (16.7, 19.8), (21.6, 24.6)]:
            slab(rear + a, rear + b, 2.92, 3.22, -0.51, (67, 70, 71))
            slab(rear + a, rear + b, 3.18, 3.21, -0.52, (85, 88, 92))
        for tile, (*_, a, b) in zip(self.tiles, BAYS):
            quad(
                layer,
                tile,
                [
                    project(rear + s, h, SIDE)
                    for s, h in [(a, 3.1), (b, 3.1), (b, 0.405), (a, 0.405)]
                ],
            )
        # Approximate a 1/48 s exposure at the actual projected ground speed.
        layer = cv.blur(layer, (21, 1))
        layer = blur(layer, 2.65)
        a = layer[..., 3:]
        col = layer[..., :3]
        shadow = (
            self.ground
            * ramp(self.road - rear, -0.51, 0.8)
            * (1 - ramp(self.road - nose, -0.8, 0.51))
        )
        # Compose premultiplied iron *over* the vehicle without changing
        # the original iron or stone anywhere else.
        rail = self.fg[..., 3:]
        src = plate.astype("f")
        delta = (1 - rail) * col + a * (self.fg[..., :3] - src)
        delta -= (1 - a) * 0.39 * shadow[..., None] * (src - self.fg[..., :3])
        return np.uint8(np.rint(src + delta * self.edge[..., None]).clip(0, 255))
