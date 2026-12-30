"""Lounge D geometry in the native 1672 x 941 window coordinate system."""

import cv2 as cv
import numpy as np


def furniture():
    """Near objects in the river ROI, including the narrow gaps under the shade."""
    block = np.zeros((286, 747), np.uint8)
    for outline in [
        [
            (0, 629),
            (54, 636),
            (78, 651),
            (106, 683),
            (131, 751),
            (149, 822),
            (212, 885),
            (227, 884),
            (342, 861),
            (445, 858),
            (465, 871),
            (0, 871),
        ],
        [
            (80, 660),
            (86, 622),
            (120, 619),
            (201, 619),
            (220, 622),
            (234, 726),
            (215, 734),
            (120, 738),
        ],
        [(151, 731), (165, 731), (166, 830), (151, 830)],
        [(206, 752), (216, 749), (244, 749), (254, 752), (253, 831), (207, 831)],
        [(264, 805), (335, 792), (411, 807), (411, 833), (263, 833)],
        [
            (119, 802),
            (153, 797),
            (219, 793),
            (322, 795),
            (398, 807),
            (423, 821),
            (423, 846),
            (413, 854),
            (413, 871),
            (148, 871),
        ],
        [(165, 858), (352, 855), (356, 871), (159, 871)],
    ]:
        cv.fillPoly(block, [np.int32(outline) - [0, 585]], 1)
    return block


def reflected_shade(rgb, water):
    """Virtual image of the nearby lamp on a nearly front-facing pane.

    A small scale change around the principal point puts the virtual lamp
    slightly farther away. Only the visible glass receives the additive return.
    """
    y, x = np.indices(water.shape[:2], dtype="f")
    u, v = (x - 836) / 0.944 + 836, (y + 585 - 470) / 0.944 + 470
    source = cv.remap(rgb, u, v, cv.INTER_LINEAR)
    shade = (v > 622) & (v < 731) & (u > 92) & (u < 217 + (v - 622) * 0.13)
    visible = shade & (source[:, :, 0] > 0.3)
    glow = cv.GaussianBlur(source * visible[:, :, None], (0, 0), 2.6)
    # Store only the incremental light in encoded space. Apply it after
    # animating the river so the glass reflection cannot ripple with the water.
    region = rgb[585:871, :747]

    def encode(a):
        return np.where(a < 0.018, a * 4.5, 1.099 * a**0.45 - 0.099)

    return 255 * (encode(region + 0.042 * glow * water) - encode(region))


def ripples(x, y, t):
    """Disperse short wavelets at different angles without sliding the far bank."""
    phase = 0.8 * np.sin(0.037 * x + 0.085 * y - 1.37 * t)
    a = np.sin(0.047 * x + 0.30 * y - 4.2 * t + phase)
    b = np.sin(0.066 * x - 0.38 * y - 3.1 * t + 0.52 * np.sin(0.1 * y + 1.75 * t))
    c = np.sin(0.119 * x + 0.27 * y + 5.1 * t + phase)
    strength = 0.74 + 0.36 * y / 286
    return (
        strength * (2.65 * a + 1.62 * c + b),
        strength * (1.02 * b + 0.68 * a - 0.44 * c),
        1.6 * a + 1.25 * b + 0.75 * c,
    )
