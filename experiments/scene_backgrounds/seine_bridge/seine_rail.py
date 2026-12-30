"""Seine D rail repair. Registered to the ungraded quay.png plate."""

import cv2 as cv
import numpy as np
from river import W
from seine_d import Silver

RAIL = np.s_[538:744, :]


def openings(rgb):
    # Each gap is continuous across a scanline. Find the two outer boundaries
    # independently so perspective, moldings and the sides of the bases survive.
    r, g, b = rgb[RAIL].transpose(2, 0, 1)
    water = ((b - r > 26) & (b > 96)) | ((r > 149) & (g > 113))
    mask = np.zeros_like(b)
    for center in (-15, 88, 193, 296, 399, 502, 605, 1064, 1169, 1275, 1380, 1486):
        lo = max(center - 40, 0)
        hi = min(center + 41, W)
        if center == 605:
            hi = 619
        if center == 1064:
            lo = 1053
        slab = water[:, lo:hi]
        left = slab.argmax(1)
        right = hi - lo - 1 - slab[:, ::-1].argmax(1)
        x = np.arange(hi - lo)[None, :]
        mask[:, lo:hi] = (
            (x >= left[:, None]) & (x <= right[:, None]) & (slab.sum(1)[:, None] >= 2)
        )
    # The final opening contains the shadow of the quay and a gold reflection.
    # Trace its actual silhouette instead of thresholding the moving highlights.
    path = np.array(
        [
            (542, 1585, 1596),
            (549, 1585, 1605),
            (555, 1583, 1611),
            (559, 1573, 1616),
            (564, 1566, 1621),
            (570, 1560, 1626),
            (575, 1560, 1626),
            (580, 1565, 1623),
            (584, 1562, 1627),
            (588, 1559, 1629),
            (607, 1559, 1628),
            (619, 1561, 1626),
            (627, 1564, 1623),
            (633, 1568, 1619),
            (638, 1570, 1616),
            (643, 1578, 1609),
            (648, 1582, 1604),
            (654, 1584, 1602),
            (660, 1584, 1602),
            (669, 1582, 1605),
            (675, 1578, 1609),
            (681, 1571, 1616),
            (684, 1563, 1620),
            (689, 1567, 1618),
            (692, 1565, 1622),
            (697, 1559, 1625),
            (701, 1559, 1624),
            (705, 1561, 1622),
            (710, 1566, 1616),
            (714, 1573, 1608),
            (718, 1579, 1600),
            (720, 1579, 1598),
            (724, 1579, 1598),
            (731, 1588, 1598),
            (740, 1588, 1598),
        ]
    )
    contour = np.vstack([path[:, [1, 0]], path[::-1, [2, 0]]])
    cv.fillPoly(mask, [contour.astype("int32")], 1, offset=(0, -RAIL[0].start))
    # Reject isolated scanline dropouts from dark ripples and reflections.
    mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, np.ones((5, 1), "uint8"))
    mask = cv.medianBlur(mask, 3)
    return cv.GaussianBlur(mask, (5, 5), 0.62)


class Rail(Silver):
    def rail_mask(self):
        self.water[RAIL] = openings(self.base)

    def __init__(self):
        super().__init__()
        # Resolve the river behind the rail separately. The shared lens then
        # sees only the near depth over the rail, avoiding a second silhouette.
        self.depth[RAIL] = 0.03
        self.matte = self.water[RAIL][:, :, None]
        self.weights = np.clip((self.matte - 0.73) / 0.27, 0, 1)
        self.norm = np.maximum(self.bokeh(self.weights[:, :, 0]), 1e-5)[:, :, None]

    @staticmethod
    def bokeh(a):
        # Additional far-plane spread before the common near-lens blur.
        return cv.GaussianBlur(a, (19, 19), 2.95)

    def ripples(self, f, t):
        super().ripples(f, t)
        crop = f[RAIL]
        # Normalized convolution uses only open water. A narrow gap must
        # never sample dark pixels from the neighboring stone.
        rgb = (crop / 255).clip(0, 1)
        linear = np.where(rgb < 0.081, rgb / 4.5, ((rgb + 0.099) / 1.099) ** (1 / 0.45))
        water = self.bokeh(linear * self.weights) / self.norm
        blurred = 255 * np.where(
            water < 0.018, 4.5 * water, 1.099 * water**0.45 - 0.099
        )
        crop += self.matte * (blurred - crop)
