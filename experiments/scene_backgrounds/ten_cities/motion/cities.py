"""The city plates use the native 1672 grid and the approved study lens."""

import subprocess as sp
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
from study import VIEWS, optics

cv.setNumThreads(3)
H, W = 941, 1672
NAMES = {
    "Budapest": (3, "danube", "C03b"),
    "Prague": (2, "vltava", "C02"),
    "Trafalgar": (7, "square", "C07b"),
}


def ramp(x, a, b):
    u = np.clip((x - a) / (b - a), 0, 1)
    return u * u * (3 - 2 * u)


def blur(x, s):
    return cv.GaussianBlur(x, (0, 0), s)


def poly(points, s=1):
    m = np.zeros((H, W), "f")
    cv.fillPoly(m, [np.int32(points)], 1)
    return blur(m, s)


def mix(a, b, w):
    return a + (b - a) * w[..., None]


def wan(name, register=None):
    # Extract local motion only. Reject DC offsets and slow exposure drift.
    takes = []
    for i in range(2):
        path = f"{name}{i}-a.mp4"
        cap = cv.VideoCapture(path)
        assert cap.get(cv.CAP_PROP_FPS) == 24
        frames = []
        while True:
            ok, f = cap.read()
            if not ok:
                break
            frames.append(cv.cvtColor(f, cv.COLOR_BGR2GRAY))
        cap.release()
        assert len(frames) == 81
        v = np.stack(frames).astype("f")
        if register is not None:
            v = register(v)
        v -= np.mean(v, axis=0)
        for a in v:
            a -= 0.92 * blur(a, 13)
        takes.append(v.clip(-48, 48))
    return takes


def phase(takes, n):
    # Forward-time, overlapped blocks. Vary the entry point and duration to
    # avoid regular resets. Never blend rigid objects or the presenter.
    starts = [-4, 57, 112, 171, 225, 285, 343]
    k = max(j for j, v in enumerate(starts) if v <= n)
    start = [2, 6, 0, 8, 1, 5, 2]

    def at(j):
        return takes[j % 2][n - starts[j] + start[j]]

    if k == 0 or n - starts[k] >= 11:
        return at(k)
    v = np.pi * 0.5 * ramp((n - starts[k]) / 11, 0, 1)
    return cv.addWeighted(at(k - 1), np.cos(v), at(k), np.sin(v), 0)


def asset(scene):
    if scene == "Budapest":
        # Preserve the bow, white superstructure, rear deck and contact line.
        return (
            [
                (34, 500),
                (40, 477),
                (51, 473),
                (56, 451),
                (213, 449),
                (220, 446),
                (275, 446),
                (302, 451),
                (318, 471),
                (358, 480),
                (350, 499),
                (271, 501),
                (79, 503),
            ],
            (21, 439, 369, 506),
            377,
        )
    if scene == "Prague":
        return (
            [
                (1376, 422),
                (1395, 420),
                (1398, 401),
                (1410, 398),
                (1439, 392),
                (1534, 392),
                (1551, 401),
                (1559, 422),
                (1571, 424),
                (1567, 439),
                (1514, 444),
                (1410, 442),
                (1385, 439),
            ],
            (1368, 388, 1579, 453),
            -222,
        )
    return (
        [(344, 481), (391, 481), (397, 486), (396, 514), (389, 518), (346, 515)],
        (342, 478, 399, 519),
        -64,
    )


def clean(scene, raw):
    pts, (l, t, r, b), dx = asset(scene)
    mask = poly(pts, 0.85)
    fill = raw.copy()
    # Borrow the quay and waterline from the same depth. For Prague continue
    # the adjacent arch shadow without duplicating the vessel.
    if scene == "Prague":
        fill[t:b, l:r] = raw[t:b, 1100 : 1100 + r - l]
    elif scene == "Trafalgar":
        fill[t:b, l:r] = raw[t:b, 279 : 279 + r - l]
    else:
        fill[t:b, l:r] = raw[t:b, l + dx : r + dx]
    support = blur(cv.dilate(mask, np.ones((9, 9), "f")), 2.1)
    base = mix(raw, fill, support)
    cv.imwrite(f"{scene}-static.png", base[:, :, ::-1].round().astype("uint8"))
    # Coordinates of the original asset stay independent of lens scaling.
    tile = raw[t:b, l:r].copy()
    y = tile.mean(2, keepdims=True)
    tile = 0.80 * tile + 0.2 * y
    tile *= np.float32([0.95, 0.994, 1.045])
    a = mask[t:b, l:r, None]
    sprite = np.dstack([tile * a, a])
    return base, sprite, (l, t)


def place(frame, sprite, x, y, sigma):
    h, w = sprite.shape[:2]
    left, top = int(x) - 16, int(y) - 16
    m = cv.warpAffine(
        sprite,
        np.float32([[1, 0, x - left], [0, 1, y - top]]),
        (w + 32, h + 32),
        flags=cv.INTER_LINEAR,
    )
    m = blur(m, sigma)
    dst = frame[top : top + h + 32, left : left + w + 32]
    dst[:] = dst * (1 - m[:, :, 3:]) + m[:, :, :3]


def lamp(img, x, y, strength, warm=True, r=4):
    x0, y0 = int(x) - 20, int(y) - 20
    if not (0 <= x0 < W - 42 and 0 <= y0 < H - 42):
        return
    v = np.arange(41, dtype="f")
    fall = np.exp(-((v + x0 - x) ** 2 + (v[:, None] + y0 - y) ** 2) / (2 * r * r))
    rgb = np.float32([1, 0.82, 0.57] if warm else [1, 0.2, 0.07])
    local = img[y0 : y0 + 41, x0 : x0 + 41]
    local += fall[:, :, None] * rgb * strength * (1 - local / 280)


def traffic(img, t):
    # Two queues through the portal openings. Hide lamps at the stone legs.
    for side in (0, 1):
        for seed in (0, 62, 157, 274, 371, 443, 516, 636, 707, 820):
            u = (seed / 930 + (1 - 2 * side) * t * 0.059) % 1
            # Apparent velocity increases approaching the Pest bank.
            x = 841 + 861 * u / (1.69 - 0.69 * u)
            y = 426 - 0.084 * (x - 841) + 2 * np.sin((x - 841) * np.pi / 790) - side * 3
            f = ramp(x, 850, 905) * (1 - ramp(x, 1637, 1668))
            for a, b in [(976, 1020), (1084, 1114), (1400, 1477), (1594, 1649)]:
                f *= 1 - ramp(x, a - 4, a + 3) * (1 - ramp(x, b - 4, b + 4))
            if f > 0:
                lamp(img, x, y, (111 if not side else 94) * f, not side, 3.5 + u * 1.1)


def masks(scene, raw):
    # Water is selected on the sharp plate, including the narrow rail openings.
    y, x = np.mgrid[0:H, 0:W].astype("f")
    if scene == "Budapest":
        m = ramp(y, 491, 498) * (1 - ramp(y, 799, 805))
        m *= 1 - poly([(1342, 480), (1672, 480), (1672, 541), (1342, 536)], 2)
        m *= 1 - poly([(927, 472), (1134, 472), (1134, 496), (926, 496)], 1.7)
        for xx in [95, 437, 763, 1116, 1470]:
            m *= ramp(abs(x - xx), 18, 23) * ramp(np.hypot(x - xx, y - 545), 19, 23)
            m *= ramp(abs(x - xx), 42, 49) + (1 - ramp(abs(x - xx), 42, 49)) * (
                1 - ramp(y, 743, 787)
            )
        for z in [585, 698]:
            m *= ramp(abs(y - z), 10, 14)
    else:
        m = ramp(y, 405, 413) * (1 - ramp(y, 795, 805))
        for xx in [142, 1524]:
            m *= 1 - (1 - ramp(abs(x - xx), 76, 83)) * ramp(y, 492, 505)
        # Dark iron, green rail and stone occlusion. Keep a generous inset.
        open_water = ramp(raw[:, :, 2], 78, 115) * ramp(
            raw[:, :, 2] - raw[:, :, 0], 3, 12
        )
        m *= (
            1
            - ramp(y, 520, 529)
            + ramp(y, 520, 529) * cv.erode(open_water, np.ones((5, 5), "f"))
        )
        m *= ramp(abs(y - 540), 14, 19)
    return blur(m, 2)


class View:
    lens = None
    register = None

    @staticmethod
    def prepare_plate(name, raw):
        return raw

    def __init__(self, name, dry=False):
        self.name = name
        idx, self.key, k = NAMES[name]
        self.raw = raw = self.prepare_plate(
            name, cv.imread(k + ".png")[:, :, ::-1].astype("f")
        )
        assert raw.shape == (H, W, 3)
        _, _, self.rail, gain, self.crop = VIEWS[idx - 1]
        base, self.sprite, self.pos = clean(name, raw)
        options = {} if self.lens is None else {"lens": self.lens}
        display = optics(Path(name + "-static.png"), self.rail, gain, 0, **options)
        self.base = cv.resize(display, (W, H), interpolation=cv.INTER_AREA)
        self.takes = None if dry else wan(self.key, self.register)
        self.street = name == "Trafalgar"
        if self.street:
            self.spray = poly(
                [
                    (0, 499),
                    (65, 494),
                    (83, 414),
                    (100, 410),
                    (122, 493),
                    (163, 504),
                    (187, 558),
                    (214, 570),
                    (200, 588),
                    (0, 588),
                ],
                3,
            )[314:624, :310]
            return
        self.buda = name == "Budapest"
        self.y, self.x = y, x = np.mgrid[388:806, 0:W].astype("f")
        self.m = masks(name, base)[388:806]
        self.weir = 442 + 0.047 * x
        # Map the crest and low water in the registered crop, tiling only the
        # high-frequency residual, never the geometry or its reflections.
        if self.buda:
            a = 534 + 0 * x
            self.v = (539 + (y - a) * 0.7) * 224 / 192 - 414 * 224 / 192
        else:
            a = self.weir
            self.v = (
                (
                    y
                    - a
                    + 442
                    + 0.047 * (256 + np.abs((x - 256 + 832) % 1664 - 832))
                    - 318
                )
                * 224
                / 208
            )
        self.tone = np.clip((base[388:806, :, 0] - base[388:806, :, 2] + 15) / 56, 0, 1)
        self.strip = self.base[388:806].copy()

    def river(self, frame, n, t, wan_frame):
        x, y = self.x, self.y
        # Broad wave groups on the whole river and smaller Wan wavelets.
        u = np.sin(0.062 * x + 0.17 * y - 3.1 * t + 0.65 * np.sin(0.059 * y - 1.7 * t))
        v = np.sin(0.028 * x - 0.45 * y + 4.8 * t + 0.75 * np.cos(0.04 * x + 1.4 * t))
        d = np.sin(0.012 * x + 0.32 * y - 2.22 * t + 0.45 * v)
        wave = 1.6 * u + v + 0.6 * d
        flicker = (u + 1.3 * v + d) * (1.55 + 3.6 * self.tone)
        if wan_frame is not None:
            _h, w = wan_frame.shape
            tx = x * (w / (768 if self.buda else 832))
            ty = self.v
            if self.buda:
                ty = 129 - abs((ty - 102 + 27) % 54 - 27)
            else:
                # Preserve the Wan spill along the crest. Sample open wavelets
                # for the water visible below the top rail.
                ty = np.where(
                    y > self.weir + 19, 125 - abs((y + 0.02 * x) % 50 - 25), ty
                )
                # Map a finite patch to each water band. Clamping a full
                # column to one row makes moving vertical bars at the piers.
                free = 126 - abs((y + 0.04 * x) % 48 - 24)
                crest = ramp(y - self.weir, -22, -9) * (1 - ramp(y - self.weir, 10, 19))
                ty = free + (ty - free) * crest
            f = cv.remap(
                wan_frame,
                tx,
                ty.astype("f"),
                cv.INTER_LINEAR,
                borderMode=cv.BORDER_REFLECT_101,
            )
            flicker += f * ((1.06 if self.buda else 1.56) + 0.54 * self.tone)
        if not self.buda:
            flicker += np.exp(-(((y - self.weir - 9) / 7) ** 2)) * 7 * v
        moved = cv.remap(
            self.strip,
            x + wave * 1.75,
            y - 388 + wave * 0.72,
            cv.INTER_LINEAR,
            borderMode=cv.BORDER_REFLECT,
        )
        self.navigation(frame, t, moved - self.strip, flicker, wave, u, v)

    def navigation(self, frame, t, movement, flicker, wave, u, v):
        x, y = self.x, self.y
        l, r = self.pos
        dx = (25.7 if self.buda else -36.7) * t
        dy = (
            0.56 * np.sin(t * 2.1)
            + 0.27 * np.cos(t * 3.7)
            + (0.12 if self.buda else -0.32) * t
        )
        # A shallow wake spreads aft. It stays on the valid water surface.
        aft = (l + dx + 18 - x) if self.buda else (x - l - dx - 194)
        level = (502 if self.buda else 442) + dy
        trail = np.clip(aft / 183, 0, 1)
        wake = (
            (1 - trail) ** 1.6
            * ramp(aft, -12, 16)
            * np.exp(-(((y - level - 0.078 * aft - 1.35 * u) / 3.6) ** 2))
        )
        flicker += wake * (39 + 6 * v)
        # Keep reflections vertically attached to the moving windows.
        dist = y - level
        sx = x - l - dx - wave
        pattern = (0.5 + 0.5 * np.cos(0.32 * sx + v)) ** 2
        reflection = (
            ramp(dist, 0, 4)
            * (1 - ramp(dist, 5, 28))
            * ramp(sx, 10, 29)
            * (1 - ramp(sx, self.sprite.shape[1] - 50, self.sprite.shape[1] - 16))
        )
        adj = (
            movement
            + flicker[:, :, None]
            + (reflection * pattern)[:, :, None] * np.float32([32, 11, -3])
        )
        adj -= reflection[:, :, None] * 10
        frame[388:806] += self.surface(adj, 2.28)
        place(frame, self.sprite, l + dx, r + dy, 3.7)
        if self.buda:
            self.deck(frame, t)

    def surface(self, delta, sigma):
        return blur(delta * self.m[..., None], sigma)

    deck = staticmethod(traffic)

    def square(self, frame, t, f):
        if f is not None:
            w = cv.resize(f, (310, 310))
            d = blur(w * self.spray, 2.55)
            frame[314:624, :310] += d[:, :, None] * 1.17
        # Bus heads behind Nelson's plinth. Keep lamp posts and the statue
        # from the locked plate, and follow the arch of the distant roadway.
        dx = 32.5 * t
        view = frame[442:544, :511].copy()
        if dx < 151:
            place(frame, self.sprite, 342 - dx, 478 - 0.043 * dx, 4.3)
        x = np.arange(511, dtype="f")
        hold = 1 - ramp(x, 247, 255)
        for u in (334, 377, 416, 459):
            hold = np.maximum(hold, 1 - ramp(abs(x - u), 1.2, 4))
        frame[442:544, :511] = mix(frame[442:544, :511], view, hold[None])
        for a, v in [(3, 27), (6.6, 24), (11.9, 29), (14.6, 23)]:
            x = 480 - (t - a + 2.5) * v
            g = ramp(x, 258, 289) * (1 - ramp(x, 455, 482))
            if g <= 0:
                continue
            y = 511 + 0.046 * (x - 405)
            lamp(frame, x, y, g * 154, True, 4.5)
            lamp(frame, x + 11, y, g * 135, True, 4.2)
            for b in range(5):
                lamp(frame, x + 4, y + 12 + b * 6, g * (23 - 3 * b), True, 5.2)

    def draw(self, n):
        frame = self.base.copy()
        t = n / 24
        action = phase(self.takes, n) if self.takes is not None else None
        if self.street:
            self.square(frame, t, action)
        else:
            self.river(frame, n, t, action)
        trim, side = round(H * self.crop), round(W * self.crop / 2)
        return cv.resize(
            frame[trim:, side : W - side].clip(0, 255).round().astype("uint8"),
            (1920, 1080),
            interpolation=cv.INTER_CUBIC,
        )


def build(name, proof=False, factory=View):
    scene = factory(name, proof)
    if proof:
        for n in [0, 162, 359]:
            cv.imwrite(f"{name}-{n}.png", scene.draw(n)[:, :, ::-1])
        return
    out = Path(name)
    out.mkdir(exist_ok=True)
    depth = ramp(np.arange(1080, dtype="f")[:, None], scene.rail * 1080, 310)
    np.save(
        out / "defocus.npy",
        np.broadcast_to((depth * 255).astype("uint8"), (1080, 1920)),
    )
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1920x1080",
        "-r",
        "25",
        "-i",
        "-",
        "-c:v",
        "libx264rgb",
        "-threads",
        "5",
        "-crf",
        "0",
        "-preset",
        "veryfast",
        str(out / "plate.mp4"),
    ]
    last = -1
    with sp.Popen(cmd, stdin=sp.PIPE) as p:
        for j in range(375):
            n = int((j + 0.5) * 24 / 25)
            if last != n:
                frame = scene.draw(n)
                last = n
            p.stdin.write(frame.tobytes())
            if n in (0, 84, 162, 260, 359):
                cv.imwrite(f"{name}-{n}.png", frame[:, :, ::-1])
        p.stdin.close()
        if p.wait():
            raise RuntimeError(name)


if __name__ == "__main__":
    for scene in sys.argv[1:]:
        if scene in NAMES:
            build(scene, "--proof" in sys.argv)
