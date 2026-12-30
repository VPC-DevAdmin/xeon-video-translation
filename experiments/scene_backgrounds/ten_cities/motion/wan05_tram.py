"""Registered changes to the Line 2 pass. Keep the approved emitter samples."""

import cv2 as cv
import numpy as np
import torch

from cities import ramp
from line2_plate import emitters, smooth_time


def glass(frame, alpha, position):
    # A flat window sees almost the same reflected world as its neighbour.
    # Low frequency Pest-side sky gaps, colonnade shadows and warm shop lights.
    # Transport the reflected world much more slowly than the pane frames.
    y, x = np.mgrid[124:271, :832].astype("f")
    rgb = frame[124:271, :, ::-1].astype("f")
    v = rgb.mean(2)
    neutral = 1 - ramp(abs(rgb[..., 0] - rgb[..., 2]), 12, 38)
    support = ramp(y - x * 0.009, 130, 148) * (1 - ramp(y - x * 0.009, 246, 263))
    pane = neutral * ramp(v, 14, 34) * (1 - ramp(v, 79, 123)) * support * alpha[124:271]
    # Reject painted uprights and dark weather seals even when motion-blurred.
    pane = cv.GaussianBlur(cv.erode(pane, np.ones((3, 5), "uint8")), (0, 0), 1.65)
    u = x + 0.115 * position + 0.053 * (y - 192)
    sky = np.exp(-0.5 * ((y - 160) / 61) ** 2)
    arch = np.zeros_like(x)
    lamps = np.zeros_like(x)
    for centre, width in [
        (40, 17),
        (117, 33),
        (269, 20),
        (330, 24),
        (488, 42),
        (598, 13),
        (734, 33),
        (881, 16),
    ]:
        arch += np.exp(-0.5 * ((u - centre) / width) ** 2)
    for cx, cy in [(183, 210), (217, 209), (405, 191), (653, 207), (680, 206)]:
        lamps += np.exp(-0.5 * (((u - cx) / 11) ** 2 + ((y - cy) / 7) ** 2))
    environment = (
        sky[..., None]
        * (0.095 + 0.905 * arch[..., None])
        * np.float32([0.30, 0.40, 0.53])
    )
    environment += lamps[..., None] * np.float32([0.82, 0.57, 0.28])
    lin = (rgb / 255) ** 2.2
    out = lin + (0.028 * pane[..., None]) * (environment - lin)
    frame[124:271] = (
        np.rint(255 * out[..., ::-1] ** (1 / 2.2)).clip(0, 255).astype("uint8")
    )


class Interaction05:
    def __init__(self, tram, version):
        self.tram = tram
        self.shadows = version in ("C", "Mix")
        nframes = len(tram.frames)
        field = np.zeros((nframes + 12, 832), "f")
        for i, (bgr, a) in enumerate(zip(tram.frames, tram.masks, strict=True)):
            field[i] = emitters(bgr, a)
            if version in ("D", "Mix"):
                glass(bgr, a, tram.spec["path"][i])
        # Broad specular footprint plus a smaller traveling bright centre.
        lobes = 0.63 * cv.GaussianBlur(
            field, (0, 0), 31, sigmaY=1.35
        ) + 0.37 * cv.GaussianBlur(field, (0, 0), 9, sigmaY=0.92)
        self.iron = cv.resize(
            smooth_time(lobes, 0.8), (1920, len(lobes)), interpolation=cv.INTER_LINEAR
        )
        self.iron /= max(0.1, float(self.iron.max()))
        self.axles = np.loadtxt("axles.csv", delimiter=",")
        self.x = np.arange(1920, dtype="f")[None, :]
        self.y = np.arange(830, 1080, dtype="f")[:, None]
        self.rail = (
            np.interp(self.x, [0, 1919], tram.spec["rail"]).astype("f") * 1080 / 480
        )
        self.sill = 995 - 0.029 * self.x

    def ground(self, plate, n):
        if not self.shadows or n >= len(self.tram.masks):
            return plate
        # Behind the running gear, before re-occlusion with the original iron.
        a = self.tram.masks[n]
        cover = cv.resize(a[315:359].mean(0)[None], (1920, 1))
        cover = np.clip(cover, 0, 1)
        shadow = cv.GaussianBlur(cover, (0, 1), 64)
        ax = np.zeros_like(self.x)
        for u in self.axles[self.axles[:, 0] == n, 2]:
            ax += np.exp(-0.5 * ((self.x - u * 1920 / 832) / 66) ** 2)
        dy = self.y - self.rail
        contact = (0.15 * shadow + 0.19 * ax * cover) * np.exp(
            -0.5 * ((dy - 3) / 15) ** 2
        )
        top = ramp(self.y - self.sill, -38, -26)
        fill = cv.GaussianBlur(cover, (0, 1), 135)
        stone = 0.04 * top * fill * (1 - 0.58 * ramp(self.y - self.sill, 0, 22))
        out = plate.copy()
        region = out[830:]
        gain = (1 - (contact * (1 - top) + stone) * (1 - self.tram.fg[830:, :, 3])) ** (
            1 / 2.2
        )
        region[:] = np.rint(region * gain[..., None]).clip(0, 255).astype("uint8")
        return out

    def metal(self, out, n, mask, facing, occlusion):
        if n >= len(self.iron):
            return out
        hot = torch.as_tensor(self.iron[n], device=out.device)[None, None, :]
        # Respect carved relief on the collars and specular response of worn paint.
        patina = ((out[1:2] - 0.011) / 0.068).clamp(0, 1)
        reflection = (
            mask * (0.12 + 0.74 * facing + 0.46 * patina) * hot * (1 - 0.55 * occlusion)
        )
        return out + reflection * out.new_tensor([0.023, 0.012, 0.004])[:, None, None]
