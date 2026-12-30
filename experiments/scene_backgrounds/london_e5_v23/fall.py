"""Projected, shutter-integrated London plane leaves in the E5 camera."""

from dataclasses import dataclass
from math import cos, pi, sin
from pathlib import Path

import cv2 as cv
import numpy as np
import torch


@dataclass(frozen=True)
class Fall:
    start: float
    duration: float
    origin: float
    drift: float
    sway: float
    width: float
    phase: float
    spin: float

    def pose(self, t):
        # A shallow glide interrupted by rolls. Fall accelerates as projected area falls.
        u = (t - self.start) / self.duration
        p = 2 * pi * u
        a = self.phase
        x = (
            self.origin
            + self.drift * u
            + self.sway * sin(2.2 * p + a)
            + 11 * sin(3.5 * p - 0.4)
        )
        y = -76 + 1232 * u + 21 * sin(2.8 * p + a)
        roll = a + self.spin * p + 0.33 * sin(2.4 * p + a)
        pitch = 0.42 + 1.18 * sin(2.3 * p + a + 1.20)
        return x, y, roll, pitch


FALLS = (
    Fall(0.93, 2.52, 241, 147, 43, 30, 0.7, 1.06),
    Fall(4.45, 2.06, 303, 247, 31, 24, 2.4, -1.27),
    Fall(10.26, 2.27, 658, 408, 35, 36, -2.8, 0.83),
)

# Outline in the 704x396 calibrated branch reference. The petiole is the pivot.
OUTLINE = np.float32(
    [
        (332, 185),
        (356, 182),
        (389, 207),
        (364, 206),
        (378, 227),
        (381, 261),
        (340, 224),
        (333, 248),
        (301, 269),
        (295, 242),
        (302, 209),
        (251, 221),
        (270, 190),
        (293, 184),
        (281, 165),
        (309, 165),
    ]
)
CENTER = np.float32([328, 196])


def rotation(roll, pitch):
    cr, sr, cp, sp = cos(roll), sin(roll), cos(pitch), sin(pitch)
    return np.array(
        [[cr, -sr * cp, sr * sp], [sr, cr * cp, -cr * sp], [0, sp, cp]], np.float32
    )


class Leaves:
    def __init__(self, path=Path("branch.png"), events=FALLS):
        self.events = events
        img = cv.imread(str(path))
        if img is None or img.shape[:2] != (720, 1280):
            raise ValueError("Missing E5 branch reference")
        img = cv.resize(img, (704, 396), interpolation=cv.INTER_AREA)
        # Sample inner lamina colors. Keep sky out of fractional coverage pixels.
        pts = np.round(0.57 * OUTLINE + 0.43 * CENTER).astype(int)
        rgb = img[pts[:, 1], pts[:, 0], ::-1].astype("f") / 255
        rgb = np.clip(rgb, [0.39, 0.30, 0.09], [0.66, 0.55, 0.30])
        self.colors = np.where(
            rgb < 0.081, rgb / 4.5, ((rgb + 0.099) / 1.099) ** (1 / 0.45)
        ).astype("f")
        xy = (OUTLINE - CENTER) / 138
        self.vertices = np.column_stack(
            [xy, 0.43 * xy[:, 0] ** 2 + 0.065 * np.sin(9 * xy[:, 1])]
        ).astype("f")

    def draw(self, frame, t):
        for j, event in enumerate(self.events):
            if not event.start <= t <= event.start + event.duration:
                continue
            x, y, _, _ = event.pose(t)
            radius = max(48, int(event.width * 0.75) + 16)
            size = 2 * radius
            left, top = round(x) - radius, round(y) - radius
            bottom = min(1080, top + size)
            if top >= 1080 or bottom <= 0:
                continue
            buf = np.zeros((size, size, 4), "f")
            for dt in np.linspace(-1 / 96, 1 / 96, 7):
                u, v, roll, pitch = event.pose(t + dt)
                basis = rotation(roll, pitch)
                xyz = self.vertices @ basis.T
                pos = xyz[:, :2] * (event.width / (1 + 0.026 * xyz[:, 2:])) + np.array(
                    [u - left, v - top]
                )
                corners = np.rint(3 * pos).astype("int32")
                pivot = np.int32(np.rint(3 * np.array([u - left, v - top])))
                # Veins, cupped blade and stem share one 3-D orientation.
                layer = np.zeros((3 * size, 3 * size, 4), "f")
                for k, b in enumerate(corners):
                    n = np.cross(xyz[k - 1], xyz[k])
                    normal = n / max(1e-6, np.linalg.norm(n))
                    shade = 0.70 + 0.21 * abs(normal[2]) - 0.13 * normal[1]
                    color = (self.colors[k] + self.colors[k - 1]) * 0.5 * shade
                    cv.fillConvexPoly(
                        layer,
                        np.array([pivot, corners[k - 1], b]),
                        (*color.tolist(), 1.0),
                    )
                cv.line(
                    layer,
                    pivot,
                    tuple(
                        np.rint(pivot - 1.07 * event.width * basis[:2, 1]).astype(int)
                    ),
                    (0.126, 0.084, 0.027, 1.0),
                    2,
                )
                buf += cv.resize(layer, (size, size), interpolation=cv.INTER_AREA) / 7
            # Premultiplied linear RGB. Nearest leaf is slightly out of focus.
            buf = cv.GaussianBlur(buf, (0, 0), (1.10, 1.25, 1.65)[j])
            y0 = max(0, top)
            rgba = torch.as_tensor(
                buf[y0 - top : bottom - top], device=frame.device
            ).permute(2, 0, 1)
            roi = frame[:, y0:bottom, left : left + size]
            roi.mul_(1 - rgba[3:]).add_(rgba[:3])
