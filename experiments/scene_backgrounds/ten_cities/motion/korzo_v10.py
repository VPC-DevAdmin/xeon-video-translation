"""Budapest V10 plate optics. Work from registered source layers, never a delivery."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from cities import H, W, blur, mix, ramp
from danube import Danube
from korzo import Korzo
from korzo_camera import PLACEMENTS, promenade, sample
from korzo_v9 import source_layers
from korzo_v9b import behind_iron, ironwork
from track_camera import project_foreground


@dataclass(frozen=True)
class Optics:
    # City is filtered in the 1080p linear exposure. Other planes use
    # the native 1672 px image, including its existing optical footprint.
    city: float
    boat: float
    fence: float
    track: float
    iron: float
    close: str = ""


LENSES = {
    "A": Optics(3.06, 2.05, 1.70, 2.63, 1.24),
    "B": Optics(2.35, 1.70, 1.51, 2.27, 1.11),
    **{key: Optics(3.06, 2.05, 1.70, 2.63, 1.24, key) for key in PLACEMENTS},
}


def exposed_track(raw, uprights):
    # Moving the railing reveals places hidden by the original posts.
    # Continue steel along its axis using the neighboring exposed bay.
    back = behind_iron(raw, uprights)
    rows, cols = np.nonzero(
        cv.dilate((uprights > 0).astype("uint8"), np.ones((5, 5), "uint8"))
    )
    sel = rows >= 648
    rows, cols = rows[sel], cols[sel]
    donor = cols + np.where(cols > 1360, -167, 167)
    back[rows, cols] = raw[rows, donor]
    # The crossbar hides ballast only, between two track heads. Extend
    # from both sides without repeating the bright strip of the steel.
    band = np.arange(703, 735)
    u = ramp(band.astype("f"), 708, 730)[:, None]
    back[band] = mix(back[685 + (band - 703) % 16], back[736 + (band - 703) % 19], u)
    # Reconstruct the rear fence from a complete bay, including the
    # missing stems covered by the old top rail. Only iron is opaque.
    x = np.arange(W)
    u = 355 + (x - 355 + 42) % 84 - 42
    fence = raw[:646, u].copy()
    # Extend verticals through the hidden section, leaving river open.
    t = np.linspace(0, 1, 33, dtype="f")[:, None]
    fence[581:614] = mix(fence[581], fence[613], t)
    fence[:534] = 0
    back[:646] = fence
    return back


def foreground(optics):
    rgb, alpha, y, x, post = source_layers()
    raw = np.dstack((rgb * alpha[..., None], alpha))
    uprights = ironwork(y, x, post)
    bars = (abs(y - 597) <= 13) | (abs(y - 719) <= 11)
    # The baked boat touches the iron finials in the still source. Use
    # the finial silhouette here so no window pixels move with the post.
    width = np.interp(
        y[:, 0],
        [
            484,
            490,
            497,
            505,
            517,
            522,
            525,
            536,
            541,
            546,
            549,
            556,
            558,
            565,
            566,
            573,
        ],
        [3, 10, 15, 19, 23, 23, 26, 22, 16, 17, 22, 20, 19, 31, 35, 34],
        left=-1,
        right=W,
    ).astype("f")[:, None]
    trim = np.clip(width + 0.5 - post, 0, 1)
    front = raw * (np.maximum(uprights, bars) * trim)[..., None]
    assert np.all(front[[597, 719], :, 3] > 0.99), "Incomplete horizontal ironwork"
    rear = exposed_track(raw, uprights) if optics.close else behind_iron(raw, uprights)
    if optics.close:
        return promenade(optics, raw, front, rear, x, y)
    front = project_foreground(front)
    back = project_foreground(rear)
    depth = project_foreground(ramp(y, 642, 672)[..., None])
    kerb = project_foreground(ramp(y, 815, 844)[..., None])
    rear = mix(blur(back, optics.fence), blur(back, optics.track), depth)
    rear = mix(rear, blur(back, 1.5), kerb)
    iron = blur(front, optics.iron)
    return iron + rear * (1 - iron[..., 3:])


class BudapestPlate(Korzo):
    def __init__(self, variant):
        self.optics = LENSES[variant]
        self.hull_sigma = self.optics.boat
        super().__init__(optical=True)
        self.fg = foreground(self.optics)

        if self.optics.close:
            y, x = np.indices((H, W), dtype="f")
            self.river_map = PLACEMENTS[self.optics.close].maps(x, y)[2]

    def river(self, frame, n, t, wan_frame):
        if not self.optics.close:
            return super().river(frame, n, t, wan_frame)
        Danube.river(self, frame, n, t, wan_frame)
        frame[:] = (
            sample(frame, self.river_map) * (1 - self.fg[..., 3:]) + self.fg[..., :3]
        )

    def lens(self, linear, original):
        # Preserve the V9b waterline. Bypass the older repeated detail
        # suppression where the city has already received its lens pass.
        base = super().lens(linear, original)
        y = np.arange(len(linear), dtype="f")[:, None]
        weight = ramp(y, 439, 553)
        sharp = blur(linear, self.optics.city)
        return mix(sharp, base, weight), np.broadcast_to(1 - weight, linear.shape[:2])

    def danube(self):
        # The previous river grade adds another blur above the river.
        # Avoid double filtering the city while retaining the bank blend.
        city = self.base[:388].copy()
        super().danube()
        t = ramp(np.arange(388, dtype="f")[:, None], 330, 388)
        self.base[:388] = mix(city, self.base[:388], t)
