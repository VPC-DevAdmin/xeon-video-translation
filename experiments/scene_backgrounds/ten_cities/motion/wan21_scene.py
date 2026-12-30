"""Post-tram quay and facade study, in 20Mix registered plate space."""
import importlib.util
import json
from contextlib import contextmanager
from pathlib import Path

import cv2 as cv
import numpy as np
from treatment import digest, direct

from buda_v20 import POLES
from cities import W, blur, ramp
from wan20_scene import Study20, envelope

PARENT21 = "NearTram-B-wan20Mix"
WINDOW = (4, 9)
GAINS = {"Mix": (1., 1.), "Plus": (1.22, 1.36)}
# Centroid at t=4s, signed velocity in px/s, body length, paint in RGB.
CARS = (
    (544, -58, 25, (108, 114, 126)),
    (327, -64, 23, (46, 55, 68)),
    (717, -54, 27, (63, 67, 76)),
    (118, 51, 24, (47, 49, 59)),
    (-110, 62, 26, (117, 118, 127)),
    (421, 57, 23, (68, 72, 85)),
)
# x,y,sigma x/y, onset, rise, hold, fall and signed amplitude.
# Soft, asymmetric excursions over lit masonry, with individually timed glazings.
LIGHTS = (
    (216, 151, 47, 37, 3.4, 2.1, .35, 2.75, 1.0),
    (440, 216, 91, 32, 4.6, 2.55, .3, 2.45, -.92),
    (104, 219, 67, 26, 5.9, 2.15, .65, 2.45, 1.0),
    (1707, 346, 66, 57, 3.2, 2.75, .18, 2.65, -.76),
    (1173, 358, 41, 43, 5.65, 2.9, .2, 2.6, .77),
    (652, 133, 13, 11, 3.8, 1.85, .15, 2.25, -.94),
    (1404, 349, 12, 12, 5.9, 1.55, .44, 1.65, 1.),
    (310, 221, 15, 19, 6.75, 1.85, .5, 2., -.97),
)
ROAD = np.s_[475:539, :800]


def parent21(previous):
    root = Path("../cities-motion-" + PARENT21)
    ref = json.loads((root / "Budapest.scene.json").read_text())
    t = ref["treatment"]
    assert t["name"] == PARENT21 and t["baseline"] == previous["treatment"]["name"]
    assert t["wan20"]["trial"] == "Mix" and t["wan19"] == previous["treatment"]["wan19"]
    for field in ("analysis", "profile", "start", "windows", "restoration",
                  "plate_sha256", "depth_sha256"):
        assert ref[field] == previous[field], field
    for name, sha in ref["source_assets"].items():
        assert digest(root / name) == sha, name
        if name not in ("motion_near.py", "trial.txt"):
            assert digest(name) == sha, name
    return ref


@contextmanager
def window_writer(path, shape, watermark=None, *, fine=False):
    # Retain all motion history, including the 25 Hz restoration clock. Both
    # cut points land on exact frames before and after the 24 Hz conversion.
    start, end = (25 * s for s in WINDOW)
    pos = 0
    with direct(path, shape, watermark, fine=fine) as push:
        def accept(frame):
            nonlocal pos
            if start <= pos < end:
                push(frame)
            pos += 1
        yield accept
        assert pos == 375


def render_window(*args, **kwargs):
    # Private copy so the locked film module and other studies remain untouched.
    spec = importlib.util.spec_from_file_location("clip21", "film.py")
    clip = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(clip)
    clip.direct = window_writer
    return clip.render(*args, **kwargs)


def facades(plate):
    for cx, cy, sx, sy, *clock in LIGHTS:
        x0, x1 = max(0, cx-3*sx), min(1920, cx+3*sx)
        y0, y1 = max(0, cy-3*sy), min(405, cy+3*sy)
        roi = np.s_[y0:y1, x0:x1]
        y, x = np.ogrid[y0:y1, x0:x1]
        dist = np.exp(-.5*(((x-cx)/sx)**2 + ((y-cy)/sy)**2)).astype("f")
        r, g, b = cv.split(plate[roi].astype("f"))
        # Protect sky, trees, clipped practicals and dark architectural recesses.
        glow = ramp(r-b, 1, 40) * ramp(g, 68, 121)
        if sx > 20:
            stone = blur(glow, 8) * ramp(g, 63, 100) * ramp(r-b, -30, 1)
            weight = (19*glow + 17*stone) * (1-ramp(g, 177, 235))
        else:
            weight = 43*glow * (1-ramp(g, 198, 241))
        yield roi, (weight*dist)[..., None] * np.float32([1.1, .9, .57]), clock


def occlusion():
    y, x = np.mgrid[ROAD].astype("f")
    # The upper edge of the embankment and the river-side trunks precede the lens.
    visible = 1 - ramp(y, 518-.009*x, 521-.009*x)
    for p, width in POLES:
        visible *= ramp(abs(x-p*1920/W), .4*width, 1.25*width+1)
    return x, y, visible


def traffic(t, grid, img, gain, sigma):
    x, y, visibility = grid
    delta = np.zeros_like(img, dtype="f")
    positions = []
    for i, (base, speed, length, paint) in enumerate(CARS):
        cx = base + speed*(t-4)
        if not -55 < cx < 855:
            continue
        sign = np.sign(speed)
        cy = 511 - .009*cx + sign*2.25
        positions.append((i, cx, cy))
        a, b = max(0, int(cx)-58), min(800, int(cx)+59)
        u = (x[:, a:b]-cx)*sign
        v = y[:, a:b]-cy
        part = delta[:, a:b]
        cabin = (1-ramp(abs(u+1), 5, 8))*(1-ramp(abs(v+3), 2.3, 3.4))
        body = (1-ramp(abs(u), length/2-1, length/2+1))*(1-ramp(abs(v), 1.7, 2.7))
        paint_rgb = np.float32(paint)
        part += (paint_rgb-img[:, a:b]-part)*body[..., None]
        part += (np.float32([34, 41, 52])-img[:, a:b]-part)*cabin[..., None]

        def footprint(dx, dy, sx, sy):
            return np.exp(-.5*(((u-dx)/sx)**2 + ((v-dy)/sy)**2))[..., None]

        # Unresolved headlamp pair and rear clusters, with a longer diffuse
        # pool ahead. Keep the source steady through partial pole occlusions.
        front = length*.44
        light = footprint(front, -.3, 2.65, 1.72)*np.float32([313, 281, 222])
        light += footprint(-front, -.1, 2.4, 1.65)*np.float32([230, 49, 20])
        light += footprint(front+9, 2.2, 12, 3)*np.float32([39, 32, 21])
        part += light * gain * (1. if sign < 0 else .84)
    return blur(delta*visibility[..., None], sigma), positions


class Study21(Study20):
    assets = (*Study20.assets, "wan21_scene.py", "render_wan21.sh")

    def __init__(self, key):
        super().__init__("Mix")
        self.quay, self.light = GAINS[key]
        self.audit21 = dict(trial=key, seconds=WINDOW, traffic=self.quay, light=self.light)
        self.grid = occlusion()
        self.guard = cv.resize(self.trans[..., 0], (1920, 1080))[ROAD].copy()[..., None]
        self.route = []
        self.levels = []

    def __call__(self, plate, n):
        fresh = n != self.last
        out = super().__call__(plate, n)
        if not 4*24 <= n < 9*24:
            return out
        if fresh:
            if not self.levels:
                self.zones = list(facades(out))
            t = n/24
            self.amts = [self.light * tm[-1]*envelope(t, *tm[:-1])
                         for _, _, tm in self.zones]
            self.levels.append([n, *self.amts])
            delta, points = traffic(t, self.grid, out[ROAD].astype("f"), self.quay,
                                    self.params["sigma_native"]*1920/W)
            self.change = delta*self.guard
            self.route.extend((n, *p) for p in points)
        out[ROAD] = np.rint(out[ROAD]+self.change).clip(0, 255).astype("uint8")
        for (roi, field, _), a in zip(self.zones, self.amts, strict=True):
            if a:
                out[roi] = np.rint(out[roi]+field*a).clip(0, 255).astype("uint8")
        return out

    def verify(self):
        super().verify()
        assert len(self.levels) == 120 and len(self.route) >= 360
        np.savetxt("quay21.csv", self.route, delimiter=",", header="n,id,x,y")
        np.savetxt("lights21.csv", self.levels, delimiter=",")
