"""V5. Isolate Wan water before the rail, and composite registered fountain takes."""

import sys

import cv2 as cv
import numpy as np

from cities import View, blur, build, mix, poly, ramp
from fourth import Fourth, sample
from revision import pedestrians


def railing(src, y):
    """Extract the dark green iron from the native plate. The spray above
    the cap rail is often dark grey too, so constrain the vertical interval."""
    g = src[:, :, 1]
    iron = (1 - ramp(g, 69, 114)) * ramp(y, 527, 531)
    iron = cv.morphologyEx(iron, cv.MORPH_OPEN, np.ones((3, 3), "f"))
    # Keep bright chips and glints on the continuous metal bars in front.
    iron = np.maximum(iron, ramp(y, 531, 533) * (1 - ramp(y, 551, 554)))
    iron = np.maximum(iron, ramp(y, 782, 784) * (1 - ramp(y, 796, 799)))
    iron = cv.morphologyEx(iron, cv.MORPH_CLOSE, np.ones((3, 3), "f"))
    cap = np.zeros_like(y)
    for points in (
        [
            (67, 807),
            (68, 546),
            (70, 522),
            (79, 520),
            (81, 512),
            (126, 498),
            (157, 497),
            (216, 512),
            (217, 520),
            (226, 521),
            (219, 556),
            (218, 806),
        ],
        [
            (1448, 807),
            (1451, 555),
            (1442, 521),
            (1454, 519),
            (1459, 512),
            (1505, 498),
            (1533, 497),
            (1594, 513),
            (1596, 521),
            (1604, 522),
            (1607, 559),
            (1604, 807),
        ],
    ):
        cap = np.maximum(cap, poly(points, 0.7)[388:806])
    return np.maximum.reduce([iron, cap, ramp(y, 805, 808)])


class Fifth(Fourth):
    def __init__(self, name, dry=False):
        if name not in ("Trafalgar", "Prague"):
            raise ValueError(name)
        super().__init__(name, dry or name == "Trafalgar")
        if self.street:
            from fountain import Fountain

            self.fountain = Fountain()
            return
        x, y = self.x, self.y
        src = cv.imread("Prague-static.png")[388:806, :, ::-1].astype("f")
        a = railing(src, y)
        # Reconstruct the defocused water plane without dragging rail pixels
        # across it. Use only visible water when estimating the signal.
        clear = 1 - cv.dilate(a, np.ones((5, 5), "f"))
        rgb = src * np.float32([0.954, 0.994, 1.035])

        def smooth(image, sigma):
            return (
                blur(image * clear[..., None], sigma)
                / np.maximum(blur(clear, sigma), 1e-5)[..., None]
            )

        water = smooth(rgb, 2.65)
        broad = smooth(rgb, 8)
        # Supply a continuous layer near the crest where the pier hides it.
        # Far inside the masonry the colour is irrelevant after occlusion.
        water = mix(broad, water, ramp(blur(clear, 2.65), 0.025, 0.48))
        self.strip = mix(self.strip, water, ramp(y, 451, 484))
        visible = blur(1 - a, 0.96)
        self.water = visible
        rail = blur(rgb * a[..., None], 0.96)
        self.base[388:806] = self.strip * visible[..., None] + rail
        self.m = ramp(y, 405, 413)
        # Register each column independently to the lip of the original Wan
        # patch. Reflect coordinates together so the spill never slips off
        # the generated strip on the far right.
        self.weir = 437 + 0.049 * x
        self.d = y - self.weir
        source_x = 256 + np.abs((x - 256 + 832) % 1664 - 832)
        self.tx = (source_x - 256) * 896 / 832
        self.ty = (437 + 0.049 * source_x - 318 + self.d) * 224 / 208
        self.spill = ramp(self.d, -6, 0) * (1 - ramp(self.d, 16, 26))
        self.travel = np.interp(self.d, *self.stream()).astype("f")
        # Behind the rail, replace the stationary surface texture. Retain
        # the overall colour and reflections of the particular bay.
        self.low = blur(self.strip, 9)
        self.open = ramp(self.d, 22, 44)
        self.under = ramp(self.d, -16, -6) * (1 - ramp(self.d, 12, 24))
        self.anchor = mix(self.strip, self.low, 0.79 * self.open + 0.18 * self.under)
        self.base[388:806] += visible[..., None] * (self.anchor - self.strip)

    def surface(self, delta, sigma):
        # Only this final, single alpha occludes the filtered change.
        return blur(delta * self.m[..., None], sigma) * self.water[..., None]

    def river(self, frame, n, t, wan_frame):
        x, y = self.x, self.y
        d = self.d
        s = self.travel
        u = sample(self.current, x + 45 + 0.049 * d, 295 + 5 * (s - t))
        v = sample(self.fine, x + 92 + 0.049 * d, 332 + 6.1 * (s - t))
        wave = 0.73 * u + 0.3 * v
        warp = wave * (1.35 - 0.70 * self.spill)
        moved = sample(self.anchor, x - 0.46 * warp, y - 388 + warp)
        # The broad surface undulates slowly. Wan supplies the breaking
        # wavelets at the lip at their native cadence on both banks.
        ripples = (u * 3.35 + v * 1.7) * (1 + 0.67 * self.open + 0.42 * self.spill)
        if wan_frame is not None:
            spill = sample(wan_frame, self.tx, self.ty)
            ripples += 1.08 * self.spill * spill
        self.navigation(frame, t, moved - self.anchor, ripples, wave, u, v)

    def square(self, frame, t, f):
        View.square(self, frame, t, None)
        self.fountain.draw(frame, round(t * 24))
        pedestrians(frame, t, False)
        self.light.apply(frame, t)


if __name__ == "__main__":
    for city in sys.argv[1:]:
        if city in ("Prague", "Trafalgar"):
            build(city, "--proof" in sys.argv, factory=Fifth)
