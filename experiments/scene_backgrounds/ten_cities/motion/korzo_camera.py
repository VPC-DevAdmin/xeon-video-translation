"""Inverse camera projection for the Budapest promenade, in source pixels."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from cities import H, W, blur, mix, ramp
from track_camera import track_vanishing_point


@dataclass(frozen=True)
class Placement:
    # Scene calibration estimates, not surveyed distances.
    gap: float
    centre: float
    rail_y: float

    def maps(self, x, y):
        vx, h = track_vanishing_point()
        # Rectify the original oblique view. Every horizontal rail, step
        # and tram track still converges to this same vanishing point.
        d = 1 - (x - W / 2) / (vx - W / 2)
        sx, sy = (x - W / 2) / d, (y - h) / d
        original = 3.95
        advance = 1 - (1.30 + self.gap) / original
        drop = 597 - h - (self.rail_y - h) * (1 - advance)
        axis = W / 2 - 55
        slide = self.centre - axis
        # Do not move the ironwork relative to its mounting surface.
        u0 = self.centre + sx * (1 - advance)
        v0 = h + drop + sy * (1 - advance)
        # Near the right frame edge the road projects below the source
        # crop. Extend only the paving, never mirror the kerb or ironwork.
        floor = 917
        extent = H - 1 - floor
        paving = floor + extent - abs((v0 - floor) % (2 * extent) - extent)
        sample_v = np.where(v0 > floor, paving, v0)
        sample_u = u0 - (v0 - sample_v) * (u0 - W / 2) / (floor - h)
        near = (sample_u, sample_v)
        # Invert perspective on the rail bed. Inverse depth falls
        # linearly across the ground and stays constant on the fence.
        top = 835
        fence = 646
        ground_y = np.maximum(sy, 0)
        inv = np.clip(
            ground_y / (top - h - drop + ground_y * advance), (fence - h) / (top - h), 1
        )
        u = axis + sx + inv * (slide - sx * advance)
        v = h + sy + inv * (drop - sy * advance)
        # The kerb and foreground pavement below the join use the exact
        # same rays as the iron layer, including every visible post base.
        fixed = v0 >= top
        rear = (np.where(fixed, sample_u, u), np.where(fixed, sample_v, v))
        # Project the distant scene as a whole. Very little parallax at
        # the castle, progressively more as the river approaches the quay.
        inv_far = original * (1 / 480 + ramp(y, 532, 803) * (1 / 28 - 1 / 480))
        river = (
            x + inv_far * (slide - (x - W / 2) * advance),
            y + inv_far * (drop - (y - h) * advance),
        )
        return near, rear, river


PLACEMENTS = {
    "E2": Placement(2.02, 718, 539),
    "E3": Placement(0.75, 520, H * 0.535),
}


def sample(layer, maps):
    return cv.remap(layer, *maps, cv.INTER_LINEAR, borderMode=cv.BORDER_REFLECT_101)


def promenade(optics, raw, front, rear, x, y):
    near_map, rear_map, _ = PLACEMENTS[optics.close].maps(x, y)
    # The bottom flange and its shadow are part of the original stone
    # pixels. Keep them intact, even in the transition through the foot.
    join = ramp(y, 835, 841)
    back = sample(mix(rear, raw, join), rear_map)
    depth = rear_map[1]
    behind = mix(
        blur(back, optics.fence), blur(back, optics.track), ramp(depth, 645, 672)
    )
    behind = mix(behind, blur(back, 1.45), ramp(depth, 815, 840))
    near = blur(sample(front, near_map), optics.iron)
    return near + behind * (1 - near[..., 3:])
