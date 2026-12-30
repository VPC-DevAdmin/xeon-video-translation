"""Optional perspective match for the V7 Budapest foreground."""

import math

import cv2 as cv
import numpy as np

from korzo import H, Korzo, W, ramp


def track_vanishing_point():
    # Track 2 (northbound, Vigado ter) and bus 16 (westbound, Chain Bridge).
    # Derived from BKK Zrt. GTFS, CC BY 4.0, https://opendata.bkk.hu/data-sources
    def bearing(north, east):
        return math.atan2(east * math.cos(math.radians(47.496)), north) % math.tau

    tram = bearing(47.496692 - 47.495581, 19.047643 - 19.048293)
    bridge = bearing(47.498462 - 47.499507, 19.041010 - 19.046418)

    # Intersect the two lines through corresponding tower crowns and
    # waterlines in C03b. Synthetic landmark spacing precludes a surveyed
    # camera solve. Use the visible span and V7's 32 mm lens assumption.
    far = np.array([1033, 269, 491])
    near = np.array([1522, 124, 531])
    ratio = (far[2] - far[1]) / (near[2] - near[1] - far[2] + far[1])
    vx, _, horizon = far - ratio * (near - far)
    f = W * 32 / 36
    heading = bridge - math.atan2(vx - W / 2, f)
    return W / 2 + f * math.tan(tram - heading), float(horizon)


def project_foreground(rgba):
    vx, horizon = track_vanishing_point()
    y, x = np.indices((H, W), dtype="f")
    # Inverse projection. Vertical posts remain vertical. Slide the crop
    # along the railing to keep the left post clear of the frame edge.
    depth = 1 - (x - W / 2) / (vx - W / 2)
    u = W / 2 - 55 + (x - W / 2) / depth
    v = horizon + (y - horizon) / depth

    # Extend the right margin by one bay with a blend between posts.
    # Continue only the pavement below the original crop, never the kerb.
    period = 634
    extended = np.concatenate([rgba, rgba[:, -period:]], axis=1)
    blend = ramp(np.arange(48, dtype="f")[None, :], 0, 47)[..., None]
    extended[:, W - 48 : W] = (
        rgba[:, -48:] * (1 - blend) + rgba[:, -period - 48 : -period] * blend
    )
    floor = 921
    sample_y = np.where(
        v > floor, H - 1 - abs((v - floor) % (2 * (H - 1 - floor)) - (H - 1 - floor)), v
    )
    u -= (v - sample_y) * (u - W / 2) / (floor - horizon)
    return cv.remap(
        extended, u, sample_y, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE
    )


class PerspectiveKorzo(Korzo):
    def __init__(self):
        super().__init__(optical=True)
        self.fg = project_foreground(self.fg)
