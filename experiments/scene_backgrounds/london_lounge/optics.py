"""Lounge E. Local lighting changes, glass return and two-plane camera motion."""

import math

import cv2 as cv
import numpy as np
from integration import camera
from lounge_d import furniture


def practicals(t):
    """Independent, bounded, continuous output changes in linear light."""

    def curve(seed):
        return sum(
            a * math.sin(w * t + seed * p)
            for a, w, p in [
                (0.013, 1.06 + seed * 0.13, 1.65),
                (0.009, 2.21 + seed * 0.21, 3.7),
                (0.005, 4.46 + seed * 0.43, 1.2),
                (0.003, 7.93 + seed * 0.36, 5.17),
            ]
        )

    return curve(1), curve(2)


def linear(z):
    z = z / 255
    return np.where(z < 0.081, z / 4.5, ((z + 0.099) / 1.099) ** (1 / 0.45))


def encode(z):
    return 255 * np.where(z < 0.018, 4.5 * z, 1.099 * np.maximum(z, 0) ** 0.45 - 0.099)


class Glass:
    """Operate on the native plate before the shared focus and camera passes."""

    transmission = 0.974

    def __init__(self, base):
        y, x = np.indices((871, 747), dtype="f")
        visible = ((x < 16) | (x >= 56)) & (x < 745) & (y < 867)
        visible[585:] &= furniture() == 0
        clear = cv.distanceTransform(visible.astype("uint8"), cv.DIST_L2, 5)
        self.glass = np.clip(clear / 2, 0, 1)[:, :, None]
        # Taper at occluders so a resample can never drag the frame or
        # furniture across the skyline. Keep the upper image edge open.
        self.travel = np.clip((clear - 2) / 11, 0, 1)
        self.x, self.y = x, y

        # Model a virtual table 13% farther away than the visible one.
        # Reflect the actual bright parts of the lamp, glass and table.
        src = linear(base[:871, :747])
        near = np.zeros_like(x)
        near[585:] = furniture()
        near *= np.clip((src[:, :, 0] - src[:, :, 2]) * 18, 0, 1)
        self.lamp = cv.GaussianBlur(near[:, :, None] * src, (0, 0), 1.3)
        self.u = 836 + (x - 836) / 0.886
        self.v = 470 + (y - 470) / 0.886
        # A broad low-level return from warm interior panelling, strongest
        # at the edges. Avoid a recognizable duplicate light in the sky.
        wood = linear(base[:871, 775:1522])
        edge = (
            0.024
            + 0.12 * np.exp(-(((x - 709) / 113) ** 2))
            + 0.065 * np.exp(-(((x - 57) / 75) ** 2))
        )
        self.room = cv.GaussianBlur(wood[:, ::-1], (0, 0), 9) * edge[:, :, None]
        self.room *= (0.55 + 0.45 * np.exp(-(((y - 240) / 235) ** 2)))[:, :, None]
        self.halo = np.exp(-(((x - 195) / 131) ** 2) - ((y - 656) / 107) ** 2)[
            :, :, None
        ] * np.array([0.014, 0.006, 0.002], "f")

        # Weight fixture and throw separately. Keep the window view clear
        # of lamp modulation and leave the interview key steady.
        y, x = np.indices(base.shape[:2], dtype="f")
        self.table = np.zeros_like(x)
        self.table[:871, :747] = (1 - self.glass[:, :, 0]) * np.exp(
            -(((x[:871, :747] - 153) / 212) ** 2) - ((y[:871, :747] - 679) / 188) ** 2
        )
        self.table[871:, :460] = 0.19 * np.exp(-(((x[871:, :460] - 162) / 155) ** 2))
        self.sconce = (
            0.54 * np.exp(-(((x - 1583) / 165) ** 2) - ((y - 262) / 250) ** 2)
            + 0.52 * np.exp(-(((x - 1579) / 61) ** 4) - ((y - 255) / 76) ** 4)
        ).clip(0, 1)
        self.response = 255 * np.where(
            base / 255 < 0.081, base / 255, 0.45 * (base / 255 + 0.099)
        )

    def apply(self, frame, t):
        table, sconce = practicals(t)
        frame += self.response * (table * self.table + sconce * self.sconce)[:, :, None]
        zoom, dx, dy = camera(t)
        # Undo the translation component of the subsequent shared camera
        # move for distant objects. Retain the common rotation and overscan.
        shift_x = 0.82 * ((zoom - 1.005) * (self.x - 836) + dx * 1672 / 1920)
        shift_y = 0.82 * ((zoom - 1.005) * (self.y - 470) + dy * 941 / 1080)
        roi = frame[:871, :747]
        far = cv.remap(
            roi,
            self.x + shift_x * self.travel,
            self.y + shift_y * self.travel,
            cv.INTER_CUBIC,
            borderMode=cv.BORDER_REFLECT_101,
        )
        reflected = self.reflection(shift_x, shift_y, table, sconce)
        transmitted = linear(far.clip(0, 255))
        roi += self.glass * (encode(self.transmission * transmitted + reflected) - roi)

    def reflection(self, shift_x, shift_y, table, sconce):
        # Virtual lamp is only a little behind the pane. Its return belongs
        # on top of the animated river and under all near objects.
        lamp = cv.remap(
            self.lamp, self.u + 0.14 * shift_x, self.v + 0.14 * shift_y, cv.INTER_LINEAR
        )
        return (1 + table) * (0.097 * lamp + self.halo) + self.room
