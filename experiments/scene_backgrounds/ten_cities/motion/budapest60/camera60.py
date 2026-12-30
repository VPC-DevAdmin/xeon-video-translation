"""Single common finish for an empty view or a new speaker. From seine_finish,
london_lounge.integration and wan14_presenter, independent of the trial assets."""

import math
import torch
import torch.nn.functional as F
from scene_render.finish import camera


def smooth(x, lo, hi):
    t = ((x - lo) / (hi - lo)).clamp(0, 1)
    return t * t * (3 - 2 * t)


def gaussian(a, sigma, step=1):
    """Separable Gaussian. Large fields are sampled on a coarse grid."""
    h, w = a.shape[-2:]
    v = a[:, None]
    if step > 1:
        v = F.avg_pool2d(v, step, step)
    s = sigma / step
    k = math.ceil(3 * s)
    g = torch.arange(-k, k + 1, dtype=a.dtype, device=a.device)
    g = torch.softmax(-0.5 * (g / s) ** 2, 0)
    v = F.conv2d(F.pad(v, (k, k, 0, 0), mode="replicate"), g.view(1, 1, 1, -1))
    v = F.conv2d(F.pad(v, (0, 0, k, k), mode="replicate"), g.view(1, 1, -1, 1))
    if step > 1:
        v = F.interpolate(v, (h, w), mode="bilinear", align_corners=False)
    return v[:, 0]


def motion(t):
    progress = max(0, min(t / 15, 1))
    push = 0.006 * progress * progress * (3 - 2 * progress)
    zoom = 1.005 + push
    dx = 1.62 * math.sin(0.55 * t) + 0.32 * math.sin(1.24 * t + 0.31)
    dy = 1.23 * math.sin(0.72 * t + 0.19) + 0.22 * math.sin(1.37 * t)
    return zoom, dx, dy


class Common:
    def lens14(self, frame, index):
        # Single highlight spread, one shared warp including the original
        # zoom and pan. Radial displacement peaks at ~1.2 px in the corners.
        lamp = smooth(frame.amax(0, keepdim=True), 0.45, 0.92) * frame
        scatter = 0.68 * gaussian(lamp, 4) + 0.32 * gaussian(lamp, 16, 4)
        frame = (frame + 0.135 * (scatter - lamp)) * (1 - 0.054 * self.radius**1.5)
        z, dx, dy = motion(index / 25)
        r = (1 + 0.0011 * self.radius) / z
        grid = torch.stack(
            ((self.xx - 959.5 - dx) * r / 960, (self.yy - 539.5 - dy) * r / 540), dim=-1
        )
        self.grid = grid
        frame = F.grid_sample(
            frame[None],
            grid,
            mode="bicubic",
            padding_mode="border",
            align_corners=False,
        )[0].clamp_min(0)
        y = (camera(frame) * self.weights).sum(0, keepdim=True)
        self.sensor = (1.09 + 0.28 * (1 - smooth(y, 0.18, 0.63))) * (
            1 - smooth(y, 0.84, 0.99)
        )
        return frame
