"""One registered radiance field and one far focus pass. No inherited city optics."""

from pathlib import Path

import cv2 as cv
import numpy as np

from cities import H, W, blur, mix, poly, ramp
from danube_v14 import collar_correction
from korzo_camera import PLACEMENTS, sample
from korzo_v10 import LENSES, foreground
from korzo_v11 import register
from wan07_city import bridge_depth

TRIALS10 = {
    "A": "bridge",
    "B": "waterfront",
    "C": "common lens",
    "D": "atmosphere",
    "Mix": "complete",
}
# Native C03b coordinates, all crops registered to the same camera.
TILES = {
    "10_span": (904, 141, 768, 432),
    "10_quay": (0, 113, 816, 459),
    "10_bank": (470, 113, 816, 459),
    "09_palace": (0, 0, 720, 408),
    "09_hill": (414, 0, 816, 459),
    "09_bridge": (904, 0, 768, 432),
}
ASSETS = ("wan10_08base.png",) + tuple("wan" + key + ".png" for key in TILES)
ROWS = 574
SIGMA = 1.88
Y = np.float32([0.2126, 0.7152, 0.0722])
DIR = Path(__file__).parent


def align(name, original):
    x, y, w, h = TILES[name]
    tile = cv.imread(str(DIR / f"wan{name}.png"))
    if tile is None or min(tile.shape[0] / h, tile.shape[1] / w) < 2:
        raise ValueError(name)
    tile = cv.resize(tile, (2 * w, 2 * h), interpolation=cv.INTER_AREA)

    def guide(t):
        return blur(cv.cvtColor(t, cv.COLOR_BGR2GRAY), 1.1)

    a = guide(original[y : y + h, x : x + w])
    b = guide(cv.resize(tile, (w, h), interpolation=cv.INTER_AREA))
    flow = cv.calcOpticalFlowFarneback(a, b, None, 0.5, 4, 31, 6, 7, 1.5, 0)
    # Do not register onto the removed ferry.
    if name == "10_quay":
        flow[311:392, :371] = 0
    d = cv.resize(blur(np.clip(flow, -7, 7), 8), (2 * w, 2 * h)) * 2
    v, u = np.indices((h * 2, w * 2), dtype="f")
    return cv.remap(
        tile,
        u + d[..., 0],
        v + d[..., 1],
        cv.INTER_CUBIC,
        borderMode=cv.BORDER_REFLECT_101,
    )[:, :, ::-1].astype("f")


def geography():
    y, x = np.mgrid[:ROWS, :W].astype("f")
    bridge = bridge_depth()[:ROWS]
    # Both openings, suspenders, full width of the roadway and foundations.
    for polygon in [
        [
            (1396, 147),
            (1637, 146),
            (1639, 365),
            (1671, 367),
            (1671, 526),
            (1342, 526),
            (1380, 391),
            (1408, 337),
        ],
        [(971, 265), (1098, 265), (1102, 424), (1138, 490), (930, 490), (960, 393)],
        [
            (866, 411),
            (962, 386),
            (1362, 352),
            (1671, 351),
            (1671, 405),
            (1320, 406),
            (904, 440),
        ],
    ]:
        bridge = np.maximum(bridge, poly(polygon, 3)[:ROWS])
    # Actual masonry-water contact including the projecting cutwaters.
    shore = np.interp(
        x,
        [0, 880, 928, 934, 1129, 1134, 1339, 1344, 1671],
        [491, 490, 489, 491, 491, 488, 488, 529, 529],
    ).astype("f")
    land = 1 - ramp(y - shore, -5, 2)
    quay = ramp(y, 256, 327) * (1 - bridge)
    return x, y, bridge, quay, land


def mosaic(key, orig, x, y):
    image = cv.resize(
        orig[:ROWS, :, ::-1], (W * 2, ROWS * 2), interpolation=cv.INTER_CUBIC
    ).astype("f")

    def add(name, coverage):
        l, t, w, h = TILES[name]
        sl = np.s_[2 * t : 2 * (t + h), 2 * l : 2 * (l + w)]
        weight = cv.resize(coverage[t : t + h, l : l + w], (2 * w, 2 * h))
        image[sl] = mix(image[sl], align(name, orig), weight)

    if key == "Mix":
        for k in ("09_palace", "09_hill", "09_bridge"):
            l = TILES[k][0]
            left = ramp(x, l + 34, l + 213) if l else 1.0
            add(k, left * (1 - ramp(y, 235, 312)))
    # Quay tile replaces the source ferry even in the native lens control.
    if key in ("B", "Mix"):
        add("10_quay", ramp(y, 237, 314) * (1 - ramp(x, 646, 811)))
        add(
            "10_bank", ramp(y, 231, 310) * ramp(x, 496, 639) * (1 - ramp(x, 1120, 1284))
        )
    elif key == "C":
        add("10_quay", (1 - ramp(x, 369, 422)) * ramp(y, 389, 426))
    if key in ("A", "B", "Mix"):
        # Overlap the tower crown by 40 native pixels. No seam at the road.
        add("10_span", ramp(x, 907, 966) * ramp(y, 142, 183))
    return image


def atmosphere(rgb, depth):
    # Aerial perspective attenuates contrast. It never convolves a surface.
    return rgb + (np.float32([118, 131, 151]) - rgb) * depth[..., None]


def city(key, lens):
    orig = cv.imread("C03b.png")
    base = cv.imread(str(DIR / "wan10_08base.png"))[:, :, ::-1].astype("f")
    assert base.shape == (ROWS, W, 3) and orig.shape == (H, W, 3)
    x, y, bridge, quay, land = geography()
    sky = ramp(base[..., 2] - base[..., 0], 16, 33) * ramp(base @ Y, 129, 168)
    depth = (0.033 + 0.105 * (1 - ramp(y, 45, 350))) * (1 - 0.87 * bridge) * (1 - sky)
    depth *= 1 - 0.87 * ramp(base[..., 0] - base[..., 2], 14, 56)
    if key == "D":
        # Isolate airlight on the locked, already focused control.
        return (atmosphere(base, depth) - base) * land[..., None]
    rgb = mosaic(key, orig, x, y)

    # Match only broad illumination, never splice a previously focused texture
    # into the new plate. Sample on a grid ~30 native pixels apart.
    def broad(im):
        return cv.resize(im, (56, 19), interpolation=cv.INTER_AREA)

    coarse = blur(broad(base) - broad(rgb), 0.72)
    # Avoid fitting the dark old bank into a different part of the river.
    temp = cv.resize(coarse, (W * 2, ROWS * 2), interpolation=cv.INTER_CUBIC)
    r, _, b = cv.split(rgb)
    emit = ramp(r - b, 29, 89) * ramp(r, 168, 245)
    rgb = np.clip(rgb + temp * (1 - 0.83 * emit[..., None]), 0, 255)
    if key == "Mix":
        rgb = atmosphere(rgb, cv.resize(depth, (2 * W, 2 * ROWS)))
    radiance = (rgb / 255) ** 2.2
    # Lamp emission is applied once, before defocus. Bloom is left to
    # the shared presenter finish. Broad stonework is not a point light.
    beam = emit * ramp(r, 200, 251) * (1 - 0.87 * ramp(blur(emit, 8), 0.12, 0.49))
    # Keep the existing warm points legible without turning lit rooms white.
    rooms = (1 - ramp(x, 655, 780)) * (1 - ramp(y, 201, 275))
    beam *= 1 - 0.70 * cv.resize(rooms, (2 * W, 2 * ROWS))
    radiance += beam[..., None] * np.float32([2.94, 1.53, 0.46])
    focused = lens(radiance)
    exposed = cv.resize(focused, (W, ROWS), interpolation=cv.INTER_AREA)
    out = 255 * np.maximum(exposed, 0) ** (1 / 2.2)
    out = np.minimum(out, 224) + 30 * (1 - np.exp(-np.maximum(out - 224, 0) / 30))
    weight = {"A": bridge, "B": quay, "C": 1.0, "Mix": 1.0}[key]
    # Only isolated tests restrict the replacement to a selected object.
    return (out - base) * (land * weight)[..., None]


def correction(key, lens):
    register()
    op = LENSES["V11C"]
    delta = np.zeros((H, W, 3), "f")
    delta[:ROWS] = city(key, lens)
    y, x = np.indices((H, W), dtype="f")
    transform = PLACEMENTS[op.close].maps(x, y)[2]
    # Reuse only the transmission of the existing premultiplied foreground.
    # The locked parent already contains all ironwork and water motion.
    trans = 1 - (foreground(op) + collar_correction(op))[..., 3:]
    d = sample(delta, transform) * trans
    return (
        cv.resize(d, (1920, 1080), interpolation=cv.INTER_CUBIC)
        .round()
        .astype(np.int16)
    )


class SingleCamera:
    rail = 0.62

    def __init__(self, key, parent):
        self.key = key
        self.calls = 0

        def lens(a):
            self.calls += 1
            assert self.calls == 1
            return blur(a, SIGMA * 2)

        self.delta = correction(key, lens)
        assert self.calls == int(key != "D")
        assert not self.delta[625:].any()
        self.reader = cv.VideoCapture(str(parent))
        assert int(self.reader.get(cv.CAP_PROP_FRAME_COUNT)) == 375
        self.last = -1
        self.j = 0

    def draw(self, n):
        assert n == self.last + 1
        self.last = n
        while int((self.j + 0.5) * 24 / 25) < n:
            assert self.reader.grab()
            self.j += 1
        ok, a = self.reader.read()
        assert ok and int((self.j + 0.5) * 24 / 25) == n
        self.j += 1
        # parent = covered static 08 + motion. Replace static by subtraction
        # and addition in the same plate coordinates, prior to the one camera.
        a = a[:, :, ::-1].copy()
        a[:625] = (a[:625] + self.delta[:625]).clip(0, 255)
        if n == 359:
            assert self.j == 375
            self.reader.release()
        return a
