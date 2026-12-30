"""Two lanes on the E5 roadway. Paint before pigeons and camera finishing."""

import math
from dataclasses import dataclass
from pathlib import Path

import cv2 as cv
import numpy as np


@dataclass(frozen=True)
class Car:
    sprite: int
    start: float
    speed: float
    phase: float
    length: float
    height: float

    def position(self, t):
        # A continuous path including all the time hidden by the towers.
        return (
            self.start
            + self.speed * t
            + 2.4 * (math.sin(0.72 * t + self.phase) - math.sin(self.phase))
        )


# Screen-right on the far side. Composite the near lane last.
CARS = (
    Car(1, 288, 36.4, 1.1, 17.2, 3.35),
    Car(2, 149, 28.6, 3.4, 16.1, 3.6),
    Car(0, 706, -35.9, 2.2, 17.4, 4.25),
    Car(1, 958, -30.7, 4.8, 16.8, 3.7),
)
CROPS = ((35, 94, 840, 440), (18, 575, 840, 880), (851, 551, 1654, 890))
STRIP = np.s_[498:556, 285:765]


def deck(x):
    return np.interp(
        x, [298, 358, 466, 570, 660, 758], [550.7, 549.2, 546.1, 542.8, 539.6, 537.3]
    )


def visible(x):
    # These boundaries track the inner jambs. The left opening looks down
    # the span. The right tower hides the road until the far portal.
    return ((x >= 298) & (x < 569.5)) | (
        (x >= 660.5) & (x < 758) & (abs(x - 680.4) > 1.1)
    )


def open_arch(rgb):
    """Replace the painted vertical bars inside the left reveal only."""
    y, x = np.indices(rgb.shape[:2], dtype="f")
    x += 285
    y += 498
    inside = (
        (x >= 297.5) & (x < 329.4) & (y >= 512 + 0.035 * (x - 313) ** 2) & (y < 550)
    )
    mask = cv.GaussianBlur(inside.astype("f"), (0, 0), 0.86)
    # A curved soffit, shadowed inner return and cooler, hazy distance.
    d = y - (513 + 0.033 * (x - 313) ** 2)
    a = np.clip(d / 10, 0, 1)
    horizon = np.clip((y - 528) / 18, 0, 1)
    val = 48 + 26 * a + 37 * horizon + 14 * np.tanh((x - 315) / 7)
    val += 11 * np.exp(-(((x - 325) / 2) ** 2))
    val += 0.14 * (cv.GaussianBlur(rgb.mean(2).astype("f"), (0, 0), 2) - 90)
    passage = val[:, :, None] + np.array([-4, 1, 6], dtype="f")
    return np.rint(rgb * (1 - mask[:, :, None]) + mask[:, :, None] * passage).astype(
        "uint8"
    )


class Road:
    def __init__(self, path=Path("../london-def/E345/traffic.png")):
        atlas = cv.imread(str(path))
        if atlas is None or atlas.shape[:2] != (941, 1672):
            raise ValueError("Need the calibrated E5 vehicle sheet")
        self.sprites = []
        for c in CARS:
            x, y, r, b = CROPS[c.sprite]
            rgb = atlas[y:b, x:r, ::-1].astype("f")
            if c.speed < 0 and c.sprite != 0:
                rgb = rgb[:, ::-1]
            # Preserve the existing roof shapes and glass. Use premultiplied
            # subpixel coverage so narrow details survive resampling.
            a = np.clip((249 - rgb.min(2)) / 29, 0, 1)
            tint = 0.79 * rgb + 0.21 * np.array([174, 181, 189], dtype="f")
            layer = np.dstack([tint * a[:, :, None], a])
            self.sprites.append(
                cv.resize(
                    layer,
                    (
                        round(8 * c.length),
                        round(8 * c.length * layer.shape[0] / layer.shape[1]),
                    ),
                    interpolation=cv.INTER_AREA,
                )
            )

    def draw(self, frame, t):
        # Input is the native BGR plate. All shading is local to the road.
        view = frame[STRIP]
        view[:] = open_arch(view[:, :, ::-1])[:, :, ::-1]
        # Continue the deck coping across the right opening, down to the
        # foreground tube. Retain the near suspension rod over the cars.
        yy, xx = np.mgrid[535:544, 660:759]
        d = yy - deck(xx)
        opacity = np.clip(d + 0.52, 0, 1) * np.clip(2.75 - d, 0, 1) * visible(xx)
        curb = np.where(d[:, :, None] < 1, [109, 94, 81], [161, 146, 129])
        area = frame[535:544, 660:759]
        area[:] = np.rint(area * (1 - opacity[:, :, None]) + curb * opacity[:, :, None])
        for car, sprite in zip(CARS, self.sprites, strict=True):
            cx = car.position(t)
            if cx < 285 or cx > 770:
                continue
            scale = 1 + 0.00019 * (cx - 465)
            near = car.speed < 0
            margin = 0 if near else 0.82
            l, r = max(285, int(cx) - 13), min(765, int(cx) + 14)
            if l >= r:
                continue
            y, x = np.mgrid[529:553, l:r].astype("f")
            # Shutter integration at half a frame. The near lane hides the far lane.
            acc = np.zeros((*x.shape, 4), "f")
            for dt in (-1 / 144, 0, 1 / 144):
                u = (x - car.position(t + dt)) * 8 / scale + sprite.shape[1] / 2
                v = (y - deck(x) + car.height * scale + margin) * 8 / scale
                acc += cv.remap(sprite, u, v.astype("f"), cv.INTER_LINEAR) / 3
            cover = np.clip(deck(x) - y + 0.1, 0, 1) * visible(x)
            # Keep the parapet post and the thin foreground tie rod intact.
            cover *= (abs(x - 311.5) > 1.1) | (y < 548)
            shade = 0.74 + 0.26 * np.clip((x - 300) / 34, 0, 1)
            shade *= 0.78 + 0.22 * np.clip((abs(x - 665) - 3) / 23, 0, 1)
            a = (0.92 * cover)[:, :, None]
            roi = frame[529:553, l:r]
            roi[:] = np.clip(
                roi * (1 - a * acc[:, :, 3:])
                + a * acc[:, :, 2::-1] * shade[:, :, None]
                + 0.5,
                0,
                255,
            )
