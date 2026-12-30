"""Re-seat the middle steel bracket on the solid pier of the locked E5 plate."""

import cv2 as cv
import numpy as np

DX, DY = 103, -42
BASEPLATE = (1193 + DX, 68 + DY, 1256 + DX, 229 + DY)
ROI = np.s_[:282, 1150:1440]


def seat(frame):
    """Fixed-camera restoration before actors, focus, lighting and sensor finish."""
    if frame.shape != (1080, 1920, 3):
        raise ValueError("Need registered E5 frame")
    y, x = np.indices((282, 290), dtype=np.float32)
    x += 1150

    def fade(z, lo, hi):
        t = np.clip((z - lo) / (hi - lo), 0.0, 1.0)
        return t * t * (3 - 2 * t)

    def sample(u, v):
        return cv.remap(frame, u, v, cv.INTER_LINEAR).astype("f")

    def mix(a, b, w):
        return a + (b - a) * w[..., None]

    # Follow surviving horizontal courses across the old mount. Recover the
    # missing arch and jamb from the intact springing on the same opening.
    plate = frame[ROI].astype("f")
    brick = sample(x + 108, y)
    arch = sample(2184 - np.minimum(x, 1228), y)
    patch = mix(brick, arch, fade(y, 95, 121) * (1 - fade(x, 1222, 1228)))
    left = fade(x, 1171, 1190)
    right = 1 - fade(x, 1286 - 0.09 * y, 1305 - 0.055 * y)
    bottom = 1 - fade(y, 234, 257)
    hole = left * right * bottom
    wall = mix(plate, patch, hole)
    # Keep rivets and the steel section intact. Raise the shoe so the
    # silhouette clears the moving presenter throughout the shot.
    steel = np.zeros(x.shape, "f")
    outline = np.int32(
        [
            (1235, 0),
            (1279, 0),
            (1256, 86),
            (1256, 228),
            (1193, 228),
            (1193, 69),
            (1209, 68),
        ]
    )
    cv.fillPoly(steel, [outline + [DX - 1150, DY]], 1.0)
    old = sample(x - DX, y - DY)
    shadow = cv.GaussianBlur(
        np.pad(steel, ((5, 0), (5, 0)), mode="edge")[:-5, :-5], (0, 0), 5
    )
    wall *= 1 - 0.38 * shadow[..., None]
    wall = mix(wall, old, cv.GaussianBlur(steel, (0, 0), 0.62))
    return np.clip(wall + 0.5, 0, 255).astype(np.uint8)
