"""Budapest V11. Rotate the promenade around its centre, retaining E2's river."""

import math
from dataclasses import dataclass, replace

import cv2 as cv
import numpy as np

from cities import H, W, blur
from korzo_camera import PLACEMENTS, sample
from korzo_v9 import source_layers
from korzo_v9b import ironwork
from korzo_v10 import LENSES
from track_camera import track_vanishing_point


@dataclass(frozen=True)
class Alignment:
    yaw: float

    @property
    def slope(self):
        # Reciprocal vanishing distance for a 32 mm equivalent lens.
        # Zero places the vanishing point at infinity.
        return math.tan(math.radians(self.yaw)) / (W * 32 / 36)

    @property
    def centre(self):
        # Keep the two outside post axes balanced either side of the lens.
        # The old E2 crop would lose the entire right post at zero yaw.
        ratio = (1.30 + PLACEMENTS["E2"].gap) / 3.95
        projected = (1474 - 202) / (2 * ratio)
        t = 2 * projected * self.slope
        return 838 - 636 * t / (1 + math.hypot(1, t))

    def maps(self, x, y):
        # Compose the change of vanishing point analytically before sampling
        # the source. Reuse the E2 ground, fence and kerb depth calculation.
        vx, horizon = track_vanishing_point()
        dx = x - W / 2
        scale = 1 + dx * (1 / (vx - W / 2) - self.slope)
        u = W / 2 + dx / scale
        v = horizon + (y - horizon) / scale
        original = PLACEMENTS["E2"]
        near, rear, _ = replace(original, centre=self.centre).maps(u, v)
        river = original.maps(x, y)[2]
        return near, rear, river


ANGLES = {"V11A": 0, "V11B": 3, "V11C": 7}


def register():
    for key, angle in ANGLES.items():
        PLACEMENTS[key] = Alignment(angle)
        LENSES[key] = replace(LENSES["E2"], close=key)


def receiver(key):
    # Match the rail mask to the same ray map as the colour pass.
    _, alpha, y, x, post = source_layers()
    bars = (abs(y - 597) <= 13) | (abs(y - 719) <= 11)
    coverage = alpha * np.maximum(ironwork(y, x, post), bars)
    near, _, _ = PLACEMENTS[key].maps(x, y)
    iron = blur(sample(coverage, near), LENSES[key].iron)
    return cv.resize(iron, (1920, 1080), interpolation=cv.INTER_CUBIC).clip(0, 1)


def geometry():
    register()
    y, x = np.indices((H, W), dtype="f")
    reference = PLACEMENTS["E2"].maps(x, y)[2]
    result = {}
    for key in ANGLES:
        view = PLACEMENTS[key]
        (u, v), (s, t), far = view.maps(x, y)
        assert all(np.array_equal(a, b) for a, b in zip(reference, far, strict=True))
        mount = (v >= 835) & (v <= 854)
        assert (
            mount.any()
            and np.array_equal(u[mount], s[mount])
            and np.array_equal(v[mount], t[mount])
        )
        assert np.all(np.diff(u[500]) > 0)
        axes = np.interp([202, 1474], u[500], x[500]) * 1920 / W
        assert axes[0] > 60 and axes[1] < 1860
        drops = {}
        for label, rows, level in (
            ("top", v, 597),
            ("lower", v, 719),
            ("fence", t, 552),
            ("track", t, 765),
            ("kerb", v, 835),
        ):
            ends = [np.interp(level, rows[:, i], y[:, i]) for i in (0, -1)]
            drops[label] = round(float((ends[0] - ends[1]) * 1080 / H), 2)
        if view.yaw == 0:
            assert max(map(abs, drops.values())) < 0.01
        else:
            assert (
                0
                < drops["fence"]
                < drops["top"]
                < drops["lower"]
                < drops["track"]
                < drops["kerb"]
            )
        result[key] = {
            "yaw": view.yaw,
            "centre": view.centre,
            "axes": axes.round(1).tolist(),
            "rise_px": drops,
        }
    return result


if __name__ == "__main__":
    print(geometry())
