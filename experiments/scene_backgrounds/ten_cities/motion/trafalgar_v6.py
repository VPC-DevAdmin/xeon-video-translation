"""Trafalgar V6. Resolve bus visibility before lens blur and hold water cadence."""

import sys

import cv2 as cv
import numpy as np

from cities import blur, build, lamp, ramp
from fountain import Fountain, Y
from fourth import Fourth
from revision import pedestrians


class SteadyFountain(Fountain):
    def __init__(self):
        super().__init__()
        # Use one registered speed per region. The opaque bowl lip hides
        # the divide between the plume (take 3) and waterfall (take 0).
        self.upper = 1 - ramp(Y[..., None], 104, 109)
        self.centres = {i: self.frames[i].mean(0) for i in (0, 3)}

    def cycle(self, i, n, period):
        clip = self.frames[i]
        k = n % period
        overlap = len(clip) - period
        if k >= overlap:
            return clip[k]
        # Keep temporal fluctuation energy through the join. An ordinary
        # linear dissolve loses half the variance midway through.
        theta = float(ramp(k, 0, overlap - 1)) * np.pi / 2
        mean = self.centres[i]
        return mean + cv.addWeighted(
            clip[period + k] - mean, np.cos(theta), clip[k] - mean, np.sin(theta), 0
        )

    def at(self, n):
        if not 0 <= n < 360:
            raise IndexError(n)
        plume = self.cycle(3, n + 46, 89)
        sheet = self.cycle(0, n + 17, 91)
        return sheet + self.upper * (plume - sheet)


class Trafalgar(Fourth):
    def __init__(self, name, dry=False):
        super().__init__(name, True)
        self.fountain = SteadyFountain()
        # Measured on C07b in plate pixels. One post crosses the bus path.
        # The recumbent lion on the stone plinth hides the departing bus.
        y, x = np.mgrid[442:544, 172:432].astype("f")
        edge = np.interp(
            y,
            [442, 480, 490, 493, 501, 503, 515, 521, 522, 544],
            [230, 230, 238, 292, 305, 313, 316, 317, 321, 321],
        )
        self.visible = (
            ramp(x - edge.astype("f"), -0.8, 0.8) * ramp(abs(x - 331), 0.8, 1.8)
        )[..., None]

    def square(self, frame, t, f):
        dx = 32.5 * t
        if dx < 153:
            m = cv.warpAffine(
                self.sprite,
                np.float32([[1, 0, 342 - 172 - dx], [0, 1, 478 - 442 - 0.043 * dx]]),
                (260, 102),
                flags=cv.INTER_LINEAR,
            )
            # The sprite is already premultiplied. Keep colour and coverage
            # together through both occlusion and the lens.
            bus = blur(m * self.visible, 4.3)
            dst = frame[442:544, 172:432]
            dst[:] = dst * (1 - bus[..., 3:]) + bus[..., :3]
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
        self.fountain.draw(frame, round(t * 24))
        pedestrians(frame, t, False)
        self.light.apply(frame, t)


if __name__ == "__main__":
    build("Trafalgar", "--proof" in sys.argv, factory=Trafalgar)
