"""Water-only experiments on the lossless, locked Budapest 11Mix plate."""

import cv2 as cv
import numpy as np

from cities import H, W, ramp
from danube_v14 import collar_correction
from korzo_camera import PLACEMENTS, sample
from korzo_v10 import LENSES, foreground
from korzo_v11 import register
from wan10_city import geography

TRIALS12 = {
    "A": "reflection energy",
    "B": "shorter crests",
    "C": "crossing waves",
    "D": "slope reflections",
    "E": "Seine transfer",
    "Mix": "combined",
}
BAND = slice(544, 744)
BASE = "67dbca9eeb5c60fd8c7b986bbc1e877fe46778a5f35775b247dfcd5563a903be"
CONTROL = "73dedd5ecc6ed1ddc04372e74c2df42a8fd773381fe34e9f42d489c29f037f6f"


def transmission():
    register()
    op = LENSES["V11C"]
    fg = foreground(op) + collar_correction(op)
    y, x = np.indices((H, W), dtype="f")
    maps = PLACEMENTS[op.close].maps(x, y)[2]
    w = 1 - geography()[-1]
    lake = sample(np.pad(w, ((0, H - len(w)), (0, 0)), constant_values=1), maps)
    mask = cv.resize(lake * (1 - fg[..., 3]), (1920, 1080)).clip(0, 1)
    assert not mask[: BAND.start].any() and not mask[BAND.stop :].any()
    return mask[BAND]


def source(path):
    c = cv.VideoCapture(str(path))
    assert c.get(cv.CAP_PROP_FRAME_COUNT) == 375 and c.get(cv.CAP_PROP_FPS) == 25
    return c


def mean_plate(path):
    # Fixed shutter camera, prior to the shared move. Sample unique times.
    c = source(path)
    total = np.zeros((200, 1920, 3), "f")
    for i in range(375):
        assert c.grab()
        if i % 5 == 0:
            ok, img = c.retrieve()
            assert ok
            total += img[BAND, :, ::-1]
    c.release()
    return total / 75


def blur(a, x, y):
    return cv.GaussianBlur(a, (0, 0), x, sigmaY=y)


def surface(x, y, t, short):
    # Moving material coordinates. Center time at mid-shot so the shear
    # between rows cannot pull a wave into a diagonal line over 15 s.
    z = np.clip((y - 9) / 176, 0, 1)
    speed = 5.4 + 11.6 * z
    u = x + speed * (t - 7.5)
    v = y + 0.65 * np.sin(0.061 * u + 0.07 * y - 1.7 * t)
    ratio = 1.13 if short else 0.83
    # Counterpropagating short waves on the same downstream current.
    # Random phase offsets and local curvature break up regular stripes.
    a = np.sin(
        ratio * 0.054 * u
        + 0.217 * v
        + 2.43 * t
        + 0.89 * np.sin(0.037 * x + 0.115 * y - 1.3 * t)
    )
    b = np.sin(
        ratio * 0.073 * u
        - 0.288 * v
        - 2.67 * t
        + 0.63 * a
        + 0.8 * np.sin(0.052 * y - 0.021 * x + 0.45 * t)
    )
    c = np.sin(ratio * 0.041 * u + 0.143 * v - 1.84 * t + 0.75 * b)
    d = np.sin(
        ratio * 0.086 * u
        - 0.192 * v
        + 2.78 * t
        + 0.61 * c
        + 0.82 * np.sin(0.026 * x - 0.1 * y + 0.9 * t)
    )
    e = np.sin(ratio * 0.109 * u + 0.351 * v - 3.32 * t + 0.6 * d)
    f = np.sin(ratio * 0.091 * u - 0.322 * v + 3.1 * t + 0.77 * b)
    return (0.68 * a + 0.59 * b + 0.48 * c + 0.64 * d + 0.35 * e + 0.41 * f), (
        0.81 * a - 0.67 * b + 0.46 * c - 0.63 * d + 0.69 * e - 0.59 * f
    )


class Water:
    rail = 0.62

    def __init__(self, key, parent, control=None):
        assert key in TRIALS12
        self.key = key
        self.j, self.last, self.checked = 0, -1, 0
        self.alpha = transmission()
        self.mean = mean_plate(parent)
        self.reader = source(parent)
        self.control = source(control) if key == "A" else None
        # Recover only from fully open pixels. Extend the clean texture
        # behind thin posts by normalized convolution. Never warp the iron.
        m = ramp(self.alpha, 0.97, 0.999)
        self.fill = m
        self.denom = np.maximum(blur(m, 9, 3), 0.001)
        clean = self.smooth(self.mean)
        self.clean = clean
        self.warm = ramp(clean[..., 0] - clean[..., 2], -10, 62)
        self.y, self.x = np.indices(m.shape, dtype="f")
        self.z = np.clip((self.y - 9) / 176, 0, 1)
        self.xx, self.yy = self.x[::2, ::2].copy(), self.y[::2, ::2].copy()
        self.safe = cv.erode(m, np.ones((9, 19), "uint8"))
        self.norm = np.maximum(blur(m, 18, 1.35), 0.001)
        self.invalid = self.alpha == 0
        self.trace = []

    def smooth(self, img):
        return blur(img * self.fill[..., None], 9, 3) / self.denom[..., None]

    def seine(self, t):
        # Port of seine_bridge/river.py Scene.ripples. Reorient along the
        # Pest view and use local Danube exposure, source and visibility.
        x, y = -self.x, self.y
        a = np.sin(0.067 * x + 0.35 * y - 3.7 * t + 0.9 * np.sin(0.104 * y + 0.8 * t))
        b = np.sin(0.101 * x - 0.48 * y + 4.27 * t + 0.47 * a)
        c = np.sin(0.031 * x + 0.19 * y - 2.14 * t + 0.71 * b)
        d = np.sin(0.061 * x - 0.13 * y - 2.8 * t + 1.25 * a)
        u = self.x - (1.4 * a + 1.25 * b + 3.1 * c + 1.5 * d)
        v = y + 0.73 * a - 0.6 * b + 1.15 * c
        tex = self.clean
        warped = cv.remap(tex, u, v, cv.INTER_LINEAR, borderMode=cv.BORDER_REFLECT_101)
        gold = ramp(warped[..., 0] - warped[..., 2], -6, 60)
        change = (3.2 + gold * 18) * (0.46 * a + 0.60 * b + 0.44 * c + 0.70 * d)
        return (warped - tex) * self.safe[..., None] + change[..., None]

    def change(self, im, t, raw=None):
        old = im - self.mean
        m = self.alpha[..., None]
        warm = self.warm[..., None]
        if self.key == "A":
            # Recover the added 11C term in isolation. The 11T plate has
            # different iron lighting, so never copy those pixels into Mix.
            w = ramp(raw[..., 0] - raw[..., 2], -1, 57)
            extra = raw * w[..., None] * m * np.float32([0.117, 0.082, 0.005])
            return -extra - 0.30 * warm * m * (old - extra)
        if self.key == "B":
            # Shorten the correlation length of the original moving field.
            broad = blur(old * self.fill[..., None], 18, 1.35) / self.norm[..., None]
            return m * (0.42 * old - 0.99 * broad)
        if self.key == "E":
            new = self.seine(t)
        else:
            h, s = surface(self.xx, self.yy, t, self.key == "Mix")
            h = cv.resize(h, (1920, 200))
            s = cv.resize(s, (1920, 200))
            # Same 3-D wave phases drive diffuse sky and broken lamp paths.
            # The projected source azimuth never travels with the current.
            spec = np.tanh(0.95 * s + 0.27 * h)
            path = self.warm * 0.9 + 0.1 * ramp(self.clean[..., 0], 145, 194)
            flash = spec * path
            if self.key == "C":
                new = ((6.8 + 11 * path) * h)[..., None]
            elif self.key == "D":
                lit = blur(flash, 2.0, 2.05)[..., None] * np.float32([21, 15, 6])
                return m * (lit - old * ramp(path, 0.02, 0.63)[..., None])
            else:
                # Temper the warm peaks and retain a cool advecting surface.
                diffuse = (5.65 + 1.65 * self.z) * h
                new = diffuse[..., None] * np.float32([0.94, 1, 1.05]) + (
                    spec * np.sqrt(path)
                )[..., None] * np.float32([18, 13, 5])
        # One lens on new radiance. Replace the old moving residual only.
        # The static average already contains the defocused foreground.
        field = blur(new, 2.05, 2.05)
        if field.ndim == 2:
            field = field[..., None]
        out = m * field - old * ramp(m, 0, 0.87)
        if self.key == "Mix":
            out -= m * warm * np.float32([10, 6, 1])
        return out

    def draw(self, n):
        assert n == self.last + 1
        self.last = n
        while int((self.j + 0.5) * 24 / 25) < n:
            assert self.reader.grab()
            if self.control:
                assert self.control.grab()
            self.j += 1
        ok, a = self.reader.read()
        assert ok and int((self.j + 0.5) * 24 / 25) == n
        self.j += 1
        frame = a[:, :, ::-1].copy()
        roi = frame[BAND]
        raw = (
            self.control.read()[1][BAND, :, ::-1].astype("f") if self.control else None
        )
        delta = self.change(roi.astype("f"), n / 24, raw)
        assert np.isfinite(delta).all()
        delta[self.invalid] = 0
        roi[:] = np.clip(np.rint(roi + delta), 0, 255)
        assert np.array_equal(roi[self.invalid], a[BAND, :, ::-1][self.invalid])
        self.trace.append(
            [n, float(np.abs(delta).mean()), float(delta.max()), float(delta.min())]
        )
        self.checked += 1
        if n == 359:
            self.reader.release()
            if self.control:
                self.control.release()
            np.savetxt(
                "river.csv",
                self.trace,
                delimiter=",",
                header="frame,mean_abs_delta,maximum,minimum",
            )
        return frame
