"""Feather the localized V24 retexture, keeping the steel and window reveals."""

import numpy as np
from masonry import Repair, smooth


class Weathered(Repair):
    def __init__(self):
        super().__init__()
        self.darken[:33] *= 1.72

    def __call__(self, frame):
        first = self.wall is None
        result = super().__call__(frame)
        if not first:
            return result
        wall = self.wall.astype("f")
        old = frame[:555, 754:1812].astype("f")
        y, x = np.indices(wall.shape[:2], dtype="f")
        x += 754
        # Feather the last two courses into old brick before the sill.
        blend = np.clip((y - 475 + 4 * np.sin(x / 17)) / 50, 0, 1)
        pipe = (
            np.exp(-(((x - 860) / 9) ** 2)) + np.exp(-(((x - 818) / 9) ** 2))
        ) * 0.45
        amount = np.maximum(blend * blend * (3 - 2 * blend), pipe)
        wall += amount[..., None] * (old - wall)
        # Fill the short crease from adjacent samples along the same courses.
        seam = (
            np.exp(-(((x - 952) / 2.6) ** 2))
            * np.clip((y - 236) / 12, 0, 1)
            * np.clip((528 - y) / 16, 0, 1)
        )
        wall += seam[..., None] * (
            0.5 * (np.roll(wall, 5, 1) + np.roll(wall, -5, 1)) - wall
        )
        # Narrow headers sample adjacent brick color with a recessed mortar join.
        for u, v, length, shade in [
            (1252, 217, 23, 0.79),
            (1378, 201, 21, 0.84),
            (1221, 332, 20, 0.82),
        ]:
            spot = (abs(x - u) < length / 2) & (abs(y - v) < 6)
            wall *= 1 - (1 - shade) * smooth(spot.astype("f"), 1.1)[..., None]
            joint = (abs(x - u - length / 2) < 1.25) & (abs(y - v) < 7)
            wall += smooth(joint.astype("f"), 0.74)[..., None] * np.array(
                [24, 24, 23], "f"
            )
        self.wall = np.clip(wall + 0.5, 0, 255).astype("uint8")
        self.changed = np.any(self.wall != frame[:555, 754:1812], axis=2)
        result[:555, 754:1812] = self.wall
        return result
