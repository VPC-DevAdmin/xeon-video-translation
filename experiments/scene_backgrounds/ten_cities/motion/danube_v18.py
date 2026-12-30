"""V18 uses the generated ferry AND water. No V17 sprite or synthetic wake."""

import cv2 as cv
import numpy as np

from cities import asset, blur, ramp
from danube_v17 import BudapestV17
from wan_ferry import LENGTH, PX_PER_FRAME, STARTS, TAKES, Passage

JOINT = {
    "model": "Wan2.2-I2V-A14B",
    "starts": STARTS,
    "frames_per_take": LENGTH,
    "overlap": LENGTH - STARTS[1],
    "fps": 24,
    "foam_highlight_compression": 0.24,
    "source": "registered joint RGB including contact, reflection and wake",
}


def contributions(n):
    if not 0 <= n < 360:
        raise IndexError(n)
    i = max(k for k, start in enumerate(STARTS) if start <= n)
    local = n - STARTS[i]
    if i and local < JOINT["overlap"]:
        # Keep the stationary conditioning frames out of interior joins.
        a = float(ramp(local, 1, JOINT["overlap"] - 2))
        if a < 1:
            yield i - 1, n - STARTS[i - 1], 1 - a
        if a == 0:
            return
    else:
        a = 1
    yield i, local, a


class BudapestV18(BudapestV17):
    def __init__(self):
        super().__init__()
        self.joint = [Passage(k) for k in range(TAKES)]
        # An expanded ceiling limits generated architecture. Keep the whole
        # hull bottom and water inside one contiguous RGB region.
        pts, _, _ = asset("Budapest")
        ceiling = np.zeros((192, 512), "uint8")
        cv.fillPoly(ceiling, [np.int32(pts) - np.int32([0, 388])], 1)
        self.roof = blur(
            cv.dilate(ceiling, np.ones((11, 11), "uint8")).astype("f"), 2.3
        )
        for take in self.joint:
            if take.raw[:, 2].min() < 0.85:
                raise ValueError(f"Check cabin registration on {take.name}")
            take.offset = take.raw[:, :2].astype("f")
            take.offset[:, 0] -= np.arange(LENGTH) * PX_PER_FRAME
            # Remove fast subpixel changes in the *measured path*. Smoothing
            # the correction instead would leave the fastest jitter intact.
            slow = cv.GaussianBlur(
                take.offset, (1, 31), 5, sigmaY=5, borderType=cv.BORDER_REPLICATE
            )
            take.offset -= slow * np.float32([0.15, 0.9])
            strip = np.stack([f[136:161, 44:596:4] for f in take.frames[::8]])
            take.balance = np.float32([128, 135, 149]) - np.median(
                strip, axis=(0, 1, 2)
            ).astype("f")

    def boat_water(self, light, wave, t):
        # Same open river and light refraction as V17. The rest of V17's
        # boat_water path would double the water interaction.
        y = self.y[:200] - 388
        x = self.x[:200]
        w = wave[:200]
        slope = np.tanh(cv.Sobel(w, cv.CV_32F, 0, 1, ksize=3) / 25)
        height = np.tanh(w / 11)
        side = np.tanh(cv.Sobel(w, cv.CV_32F, 1, 0, ksize=3) / 6)
        edge = ramp(y, 104, 126) * (1 - ramp(y, 160, 197))
        light[:200] = cv.remap(
            light[:200],
            x + edge * (7 * side + 3 * height),
            y + edge * 3 * slope,
            cv.INTER_LINEAR,
            borderMode=cv.BORDER_REPLICATE,
        )
        return (round(t * 24),)

    def draw_hull(self, frame, n):
        travel = PX_PER_FRAME * n
        lo = max(0, int(travel) - 174)
        hi = int(travel) + 431
        # Native, unprojected plate. The promenade and Parth are composited
        # later, so all water between the bars shares the same action.
        x = self.x[:192, lo:hi]
        y = self.y[:192, lo:hi] - 388
        s = x - travel
        roof = cv.remap(self.roof, s, y, cv.INTER_LINEAR)
        water = ramp(y, 103, 111) * (1 - ramp(y, 142, 182))
        reach = ramp(s, -160, -50) * (1 - ramp(s, 370, 422))
        support = np.maximum(roof, water * reach)
        self_zone = 1 - ramp(y, 117, 170)
        rgb = np.zeros((*x.shape, 3), "f")
        alpha = np.zeros_like(x)
        for index, k, weight in contributions(n):
            take = self.joint[index]
            dx, dy = take.offset[k]
            # Correct drift of the take as a single image at the contact line,
            # tapering the correction out to the fixed river at the margins.
            hold = self_zone * ramp(s, -128, 24) * (1 - ramp(s, 355, 422))
            u = x - take.x0 + dx * hold
            v = y + dy * hold
            edge = ramp(u, 1, 36) * (1 - ramp(u, 606, 638))
            a = support * edge * weight
            image = cv.remap(take.frames[k], u, v, cv.INTER_CUBIC).astype("f")
            # One grade per take, no per-frame histogram matching.
            cabin = (image - 111) * 0.89 + 111
            water_mix = ramp(y, 108, 124)[..., None]
            river = image + take.balance
            # Keep white foam below the warm lights without changing timing.
            foam = np.maximum(0, river.min(axis=2, keepdims=True) - 159)
            river -= JOINT["foam_highlight_compression"] * foam
            image = cabin + water_mix * (river - cabin)
            rgb += image * a[..., None]
            alpha += a
        layer = blur(np.dstack((rgb, alpha)), self.hull_sigma)
        dst = frame[388:580, lo:hi]
        dst[:] = dst * (1 - layer[..., 3:]) + layer[..., :3]
