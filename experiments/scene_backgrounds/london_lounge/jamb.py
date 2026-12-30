"""Lounge J. Window geometry, reflected room and light transport at the sill."""

from pathlib import Path

import cv2 as cv
import numpy as np
from lounge_d import furniture
from optics import Glass, encode, linear, practicals

PANE_RIGHT = 719
PANE_BOTTOM = 780
LAMP_SCALE = 0.853
RETURN = 0.084
SECONDARY = 0.22


def ramp(d, width):
    t = np.clip(d / width, 0, 1)
    return t * t * (3 - 2 * t)


def install(base):
    """Composite just the new millwork before computing lens and wave masks."""
    asset = cv.imread(str(Path(__file__).with_name("joinery_j.png")))
    if asset is None or asset.shape != base.shape:
        raise ValueError("Lounge J needs its registered 1672 x 941 joinery asset")
    trim = asset[:, :, ::-1].astype("f")
    # The near edge of the casing is left of the optical center. Where
    # the sill meets it, the far end of the return hides behind the casing.
    # Project the sill texture up to the stop and shade the contact joint.
    y, x = np.indices((54, 94), dtype="f")
    y += 785
    x += 660
    far_edge = 836 + (754 - 836) * (785 - 470) / (839 - 470)
    edge = 836 + (far_edge - 836) * (y - 470) / (785 - 470)
    u = 660 + (x - 660) * (709 - 660) / (754 - 660)
    surface = cv.remap(trim, u, y, cv.INTER_LINEAR)
    corner = (1 - 0.55 * np.exp(-np.maximum(edge - x, 0) / 13)) * (
        1 - 0.58 * np.exp(-(754 - x) / 3)
    )
    trim[785:839, 660:754] = surface * corner[:, :, None]
    y, x = np.indices(base.shape[:2], dtype="f")
    # Preserve the original sky, deck, water, presenter wall and furniture.
    weight = ramp(x - 716, 3) * (1 - ramp(x - 798, 26))
    sill = ramp(y - 777, 3) * ramp(x - 120, 12) * (1 - ramp(x - 798, 26))
    # Blend the registered furniture edges at the new occlusion. The old
    # outline includes water pixels formerly visible between the props.
    props = np.zeros_like(x, dtype="uint8")
    props[585:871, :747] = furniture()
    props[856:, :520] = np.maximum(
        props[856:, :520],
        (
            x[856:, :520]
            < np.interp(
                y[856:, 0],
                [856, 863, 875, 889, 910, 940],
                [389, 425, 465, 479, 485, 491],
            )[:, None]
        ),
    )
    sill *= 1 - ramp(cv.distanceTransform(props, cv.DIST_L2, 5) - 6, 9)
    weight = np.maximum(weight, sill)
    base += weight[:, :, None] * (trim - base)


class Recess(Glass):
    """Two glazing surfaces with different reflected depths and a lit frame."""

    def __init__(self, base):
        super().__init__(base)
        x, y = self.x, self.y
        visible = (self.glass[:, :, 0] > 0) & (x < PANE_RIGHT) & (y < PANE_BOTTOM)
        clear = cv.distanceTransform(visible.astype("uint8"), cv.DIST_L2, 5)
        self.glass = np.minimum(self.glass, ramp(clear, 2)[:, :, None])
        self.travel = ramp(clear - 2, 11)
        # A front-facing pane maps a light a fraction h of the camera
        # distance in front of the glass to scale (1-h)/(1+h). The rear
        # interface has a slightly more distant virtual image.
        self.u = 836 + (x - 836) / LAMP_SCALE
        self.v = 470 + (y - 470) / LAMP_SCALE
        self.reflectance = (RETURN + 0.012 * ((x - 836) / 836) ** 4)[:, :, None]
        self.transmission = 1 - self.reflectance
        self.glow = np.exp(-(((x - 253) / 106) ** 2) - ((y - 650) / 87) ** 2)[
            :, :, None
        ] * np.array([0.016, 0.007, 0.002], "f")
        # Diffuse room return is a projected run of wood from the lounge,
        # kept dim enough for midtone separation through the glass.
        back = linear(base[:870, 840:1530])
        self.panels = cv.GaussianBlur(back, (0, 0), 8)
        self.pu = (x - 85) * 1.68
        self.pv = (y - 470) * 1.68 + 470
        self.room_weight = (
            0.44 + 0.45 * ramp(x - 430, 270) + 0.35 * ramp(200 - x, 170)
        )[:, :, None]
        # Soft sky and lamp spill on the sill and stepped frame. Limit
        # reflected paths to actual material, never to the chair or table.
        sy, sx = np.indices((54, 622), dtype="f")
        sx += 132
        sy += 785
        self.sill = np.s_[785:839, 132:754]
        material = np.pad(furniture()[200:254, 132:], ((0, 0), (0, 7)))
        # Fade the lighting at contact rather than outlining the furniture
        # polygon. The chair, table and leather book are warm in this shot.
        clear_sill = cv.GaussianBlur(1 - material.astype("f"), (0, 0), 4)
        wood = base[self.sill]
        self.open_sill = (clear_sill * ramp(wood[:, :, 2] - wood[:, :, 0] + 8, 18))[
            :, :, None
        ]
        self.cool = (
            (0.16 + 0.14 * ramp(839 - sy, 54)) * ramp(754 - sx, 48) * ramp(sy - 785, 8)
        )
        self.warm = 0.115 * np.exp(-(((sx - 192) / 182) ** 2)) * ramp(sy - 785, 14)
        self.trim = np.s_[:, 719:891]
        tx = np.arange(719, 891, dtype="f")[None, :, None]
        self.sky_return = 0.095 * np.exp(-(((tx - 727) / 5) ** 2)) + 0.029 * np.exp(
            -(((tx - 770) / 11) ** 2)
        )
        self.room_return = 0.035 * np.exp(-(((tx - 783) / 6) ** 2)) + 0.009 * np.exp(
            -(((tx - 805) / 28) ** 2)
        )
        ty = np.arange(941, dtype="f")[:, None, None]
        self.sky_return = self.sky_return * (
            1 - ramp(ty - 763, 20) * (1 - ramp(tx - 754, 10))
        )
        self.room_return = self.room_return * (1 - 0.67 * ramp(ty - 360, 500))
        self.sky = linear(base[80:245, 170:626]).mean(axis=(0, 1))
        self.lamp_color = linear(base[645:706, 135:201]).mean(axis=(0, 1))

    def reflection(self, shift_x, shift_y, table, sconce):
        # The lamp, its glass return, and the far skyline have distinct
        # parallax. Never warp an already blended reflection with water.
        u = self.u + (1 / LAMP_SCALE - 1) * shift_x
        v = self.v + (1 / LAMP_SCALE - 1) * shift_y
        primary = cv.remap(self.lamp, u, v, cv.INTER_LINEAR)
        secondary = cv.remap(
            self.lamp, u + 0.009 * (u - 836), v + 0.009 * (v - 470), cv.INTER_LINEAR
        )
        wood = cv.remap(
            self.panels,
            self.pu + 0.68 * shift_x,
            self.pv + 0.68 * shift_y,
            cv.INTER_LINEAR,
            borderMode=cv.BORDER_REFLECT_101,
        )
        light = (1 - SECONDARY) * primary + SECONDARY * secondary
        return self.reflectance * (
            light * (1 + table) + wood * self.room_weight * (1 + sconce * 0.3)
        ) + self.glow * (1 + table)

    def light_sill(self, frame, t):
        table, _ = practicals(t)
        # Project the sky onto the horizontal sill. Warm grazing light
        # fades with distance to the lamp. Ground it under the bronze stop.
        sill = frame[self.sill]
        bounce = self.cool[:, :, None] * self.sky + self.warm[
            :, :, None
        ] * self.lamp_color * (1 + table)
        sill += self.open_sill * (encode(linear(sill) + bounce) - sill)

    def apply(self, frame, t):
        super().apply(frame, t)
        self.light_sill(frame, t)
        _, sconce = practicals(t)
        trim = frame[self.trim]
        outside = linear(frame[:780, 684:712]).mean(axis=1, keepdims=True)
        outside = cv.GaussianBlur(outside, (1, 49), 10)
        outside = np.pad(outside, ((0, 161), (0, 0), (0, 0)), mode="edge")
        ambient = self.sky_return * (0.3 * self.sky + 0.7 * outside)
        warm = self.room_return * (1 + sconce) * self.lamp_color
        trim[:] = encode(linear(trim) + ambient + warm)
