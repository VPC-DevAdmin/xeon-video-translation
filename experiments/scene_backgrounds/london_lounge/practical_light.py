"""Lounge L. Use K's flush window, retaining the original presenter and exterior."""

from pathlib import Path

import cv2 as cv
import numpy as np
from jamb import Recess, ramp
from optics import Glass, encode, linear

# Increased reflected radiance comes from the brighter source before highlight
# compression. Glass reflectance and location stay the same as in J.
SHADE_RADIANCE = 2.35


def install_trim(base):
    asset = cv.imread(str(Path(__file__).with_name("joinery_k.png")))
    if asset is None or asset.shape != base.shape:
        raise ValueError("Expected the registered 1672 x 941 Lounge K reference")
    # Only sample the empty joinery strip. Undo the small camera displacement
    # in the concept. Match the pane cut at x=719 and the sill lip at y=839.
    y, x = np.indices((941, 220), dtype="f")
    x += 640
    trim = cv.remap(
        asset[:, :, ::-1],
        x + 11,
        y + 2,
        cv.INTER_LINEAR,
        borderMode=cv.BORDER_REPLICATE,
    )
    weight = ramp(x - 716, 3)
    weight = np.maximum(weight, ramp(x - 640, 69) * ramp(y - 780, 6))
    weight *= 1 - ramp(x - 766, 94)
    region = base[:, 640:860]
    region += weight[:, :, None] * (trim - region)


def light_room(base):
    """Restore the luminous shade centers, retaining warm cloth at the edges."""
    for x0, y0, cx, cy, w, h, rx, ry in (
        (55, 586, 152, 677, 204, 172, 69, 56),
        (1510, 164, 1580, 247, 152, 175, 45, 52),
    ):
        crop = base[y0 : y0 + h, x0 : x0 + w]
        y, x = np.indices(crop.shape[:2], dtype="f")
        d = ((x + x0 - cx) / rx) ** 2 + ((y + y0 - cy) / ry) ** 2
        cloth = ramp(crop[:, :, 1] - 92, 58) * ramp(
            crop[:, :, 0] - crop[:, :, 2] - 26, 37
        )
        strength = (
            cloth * (1 - ramp(d - 1.4, 0.96)) * (0.60 + 0.40 * np.exp(-1.35 * d))
        )[:, :, None]
        # Smooth highlight shoulder and progressive desaturation as the
        # emitter approaches camera white. Keep the brightest channel bounded.
        white = np.array([253, 243, 211], "f")
        crop += strength * (white - crop).clip(min=0)
    # Warm light falls down the wood under the shade. Let the wood grain
    # modulate the pool and attenuate it at the fixture's dark metalwork.
    wood = base[:, 1350:]
    y, x = np.indices(wood.shape[:2], dtype="f")
    x += 1350
    width = 73 + 0.25 * np.maximum(y - 294, 0)
    pool = np.exp(-(((x - 1581) / width) ** 2) - ((y - 341) / 223) ** 2)
    pool *= ramp(y - 284, 49) * ramp(wood[:, :, 0] - 18, 45)
    above = (
        0.32
        * np.exp(-(((x - 1581) / 95) ** 2) - ((y - 160) / 105) ** 2)
        * (1 - ramp(y - 153, 46))
    )
    light = linear(wood)
    wood[:] = encode(
        light
        + (pool + above)[:, :, None]
        * (light + 0.012)
        * np.array([1.82, 1.67, 1.3], "f")
    )
    # The table lamp also throws light on the adjacent upholstered arm.
    chair = base[665:, :136]
    y, x = np.indices(chair.shape[:2], dtype="f")
    cover = ramp(chair[:, :, 0] - chair[:, :, 2] - 12, 22) * (
        1 - ramp(chair[:, :, 1] - 99, 37)
    )
    spill = cover * np.exp(-(((x - 128) / 95) ** 2) - ((y - 77) / 135) ** 2)
    chair[:] = encode(
        linear(chair) * (1 + spill[:, :, None] * np.array([0.57, 0.39, 0.26], "f"))
    )


class FlushGlass(Recess):
    def __init__(self, base):
        super().__init__(base)
        # The light source in the virtual image precedes sensor roll-off.
        y, x = self.y, self.x
        shade = ramp(y - 597, 20) * (1 - ramp(y - 732, 12)) * (1 - ramp(x - 229, 12))
        shade *= ramp(base[:871, :747, 1] - 105, 64)
        # The camera desaturates the shade center. Restore its warm spectrum
        # before projecting the much dimmer reflection.
        emitter = SHADE_RADIANCE * np.array([1.0, 0.74, 0.50], "f")
        self.lamp *= 1 + (emitter - 1) * shade[:, :, None]
        self.lamp = cv.GaussianBlur(self.lamp, (0, 0), 3.9)
        self.glow *= 1.55
        # Dynamic spill on the wall below the fixture inherits its timing.
        self.sconce += (
            (1 - self.sconce)
            * 0.53
            * np.exp(
                -(((np.arange(1672, dtype="f")[None, :] - 1581) / 122) ** 2)
                - ((np.arange(941, dtype="f")[:, None] - 425) / 211) ** 2
            )
        )
        self.open_sill[:, :, 0] *= 1 - ramp(np.arange(132, 754, dtype="f") - 713, 6)
        self.warm *= 1.7

    def apply(self, frame, t):
        # J's projecting bronze post is gone, including its specular bands.
        Glass.apply(self, frame, t)
        self.light_sill(frame, t)
