"""V3. Optics at delivery resolution, before emission bloom and tone mapping."""

import itertools
import sys

import cv2 as cv
import numpy as np

from cities import NAMES, H, W, blur, build, mix, poly, ramp
from revision import Second


def region(name):
    # Coordinates belong to the locked native plates. Preserve the far shore
    # through both portals and below the suspension chains.
    if name == "Trafalgar":
        return poly(
            [
                (450, 313),
                (550, 247),
                (890, 176),
                (1090, 0),
                (1671, 0),
                (1671, 594),
                (981, 578),
                (480, 520),
            ],
            12,
        )
    if name != "Budapest":
        raise ValueError(name)
    pieces = [
        [
            (842, 414),
            (983, 394),
            (1488, 345),
            (1671, 343),
            (1671, 404),
            (1420, 401),
            (1100, 417),
            (858, 445),
        ],
        [
            (930, 492),
            (939, 451),
            (971, 439),
            (976, 268),
            (967, 239),
            (1092, 239),
            (1101, 276),
            (1096, 432),
            (1128, 462),
            (1134, 493),
        ],
        [
            (1340, 532),
            (1356, 470),
            (1380, 449),
            (1381, 365),
            (1406, 354),
            (1406, 196),
            (1386, 124),
            (1652, 122),
            (1634, 193),
            (1634, 360),
            (1669, 367),
            (1671, 532),
        ],
    ]
    openings = [
        [(1022, 316), (1057, 313), (1057, 378), (1022, 380)],
        [(1505, 204), (1570, 204), (1570, 346), (1505, 346)],
    ]
    mask = np.maximum.reduce([poly(p, 5) for p in pieces])
    for p in openings:
        mask *= 1 - poly(p, 4)
    # Narrow cables follow the span, including their lamps.
    cables = np.zeros_like(mask)
    for pts in [
        [(865, 422), (928, 394), (966, 358), (984, 335)],
        [(1015, 310), (1060, 352), (1116, 382), (1155, 392)],
        [(1245, 377), (1308, 351), (1368, 306), (1410, 256)],
        [(1487, 200), (1546, 248), (1612, 290), (1671, 321)],
    ]:
        cv.polylines(cables, [np.int32(pts)], False, 1.0, 18)
    return np.maximum(mask, blur(cables, 5))


class Third(Second):
    # Optional closer pass of the same small launch, keeping the water contact.
    hull_scale = 1.20
    facade = (4.9, 3.92, 3)

    @staticmethod
    def prepare_plate(name, raw):
        if name != "Trafalgar":
            return raw
        rail = cv.imread("TrafalgarStone.png")
        if rail is None or rail.shape != raw.shape:
            raise ValueError("Need the registered TrafalgarStone insert")
        return mix(
            raw,
            rail[:, :, ::-1].astype("f"),
            ramp(np.arange(H, dtype="f")[:, None], 573, 583),
        )

    def lens(self, linear, original):
        if self.name == "Prague":
            return original
        h, w = original.shape[:2]
        # Projected distance along a receding facade tracks inverse depth.
        # Keep illumination, contrast and light discs in the same linear pass.
        x = np.arange(w, dtype="f")[None, :] * W / w
        if self.name == "Trafalgar":
            far, near, levels = self.facade
            u = np.clip((x - 465) / 1207, 0, 1)
        else:
            far, near, levels = 4.55, 3.02, 3
            u = np.clip((x - 1010) / 504, 0, 1)
        mask = cv.resize(region(self.name), (w, h), interpolation=cv.INTER_LINEAR)
        # Interpolate lens widths by variance, all from the clean image.
        sigmas = np.linspace(far, near, levels)
        sigma = far + (near - far) * u
        layer = blur(linear, far)
        for a, b in itertools.pairwise(sigmas):
            k = np.clip((a * a - sigma**2) / (a * a - b * b), 0, 1).astype("f")
            layer = mix(layer, blur(linear, float(b)), k)
        return mix(original, layer, mask)


if __name__ == "__main__":
    for city in sys.argv[1:]:
        if city in NAMES:
            build(city, "--proof" in sys.argv, factory=Third)
