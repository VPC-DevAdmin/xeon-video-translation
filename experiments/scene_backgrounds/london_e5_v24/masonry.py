"""Repair only exposed brick fields in the calibrated, locked E5 plate."""

from pathlib import Path

import cv2 as cv
import numpy as np
import pier


def smooth(a, s):
    return cv.GaussianBlur(a, (0, 0), s)


def brickwork(plate, atlas):
    y, x = np.indices(plate.shape[:2], dtype="f")
    mask = np.zeros_like(x)
    # Keep the arches, pipes, window reveals and all three steel mounts.
    for points in [
        [
            (759, 0),
            (819, 0),
            (819, 111),
            (810, 111),
            (810, 147),
            (820, 147),
            (823, 426),
            (810, 426),
            (810, 463),
            (821, 463),
            (821, 528),
            (759, 528),
        ],
        [
            (857, 0),
            (882, 0),
            (879, 235),
            (951, 235),
            (951, 217),
            (973, 217),
            (973, 526),
            (862, 526),
            (862, 462),
            (871, 462),
            (871, 424),
            (858, 424),
            (858, 146),
            (870, 146),
            (870, 111),
            (857, 111),
        ],
        [
            (1209, 210),
            (1226, 208),
            (1226, 141),
            (1291, 139),
            (1291, 189),
            (1363, 189),
            (1363, 136),
            (1427, 136),
            (1440, 173),
            (1440, 517),
            (1209, 517),
        ],
        [
            (1708, 152),
            (1755, 151),
            (1803, 281),
            (1803, 546),
            (1724, 546),
            (1724, 514),
            (1708, 514),
        ],
    ]:
        cv.fillPoly(mask, [np.int32(points)], 1)
    # Multiply by local illumination to retain water staining and natural falloff.
    im = plate.astype("f")
    mask *= np.clip((im.mean(2) - 19) / 22, 0, 1)
    shade = smooth(im * mask[..., None], 10) / np.maximum(
        0.025, smooth(mask, 10)[..., None]
    )
    ty = (y + 0.004 * (x - 1270) + 4) / 16.5
    # Project successive stretches of the atlas with staggered short headers.
    # Shift the texture at a mortar bed instead of repeating the same pattern.
    tx = x - 740 + 210 * np.floor(ty / 24)
    tx += np.where(x > 1650, -590, np.where(x > 1150, -200, 0))
    u = (tx * 1.85 + 0.65 * np.sin(y * 0.071 + x * 0.04)) % 1230 + 10
    v = (ty % 24) * 22 + 22 + 0.55 * np.sin(x * 0.059 + y * 0.02)
    tex = cv.remap(smooth(atlas[:620].astype("f"), 0.62), u, v, cv.INTER_LINEAR)
    detail = tex / np.maximum(38, smooth(tex, 19)) - 1
    target = shade * (1 + 0.78 * detail)
    alpha = (0.90 * smooth(mask, 1.6))[..., None]
    return np.clip(im + alpha * (target - im) + 0.5, 0, 255).astype("uint8")


class Repair:
    def __init__(self):
        self.wall = None
        self.atlas = cv.imread(str(Path("warehouse.png")))[:, :, ::-1]
        y, x = np.indices((38, 32), dtype="f")
        self.darken = (
            np.exp(-(((x - 26) / 6) ** 2))
            * np.clip((y - 5) / 19, 0, 1)
            * np.clip((34 - y) / 4, 0, 1)
            * 15
        )[..., None]

    def __call__(self, frame):
        out = frame.copy()
        if self.wall is None:
            out[pier.ROI] = pier.seat(frame)
            area = np.s_[:555, 754:1812]
            self.wall = brickwork(out, self.atlas)[area].copy()
            self.changed = np.any(self.wall != frame[area], axis=2)
        np.copyto(out[:555, 754:1812], self.wall, where=self.changed[..., None])
        # Only shade the bright return above the moving traffic lane.
        arch = out[511:549, 298:330]
        arch[:] = np.maximum(0, arch.astype("f") - self.darken + 0.5).astype("uint8")
        return out
