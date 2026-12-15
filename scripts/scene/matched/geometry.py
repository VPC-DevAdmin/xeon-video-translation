"""Aligned DAViD normals and MediaPipe landmarks in source pixel coordinates."""

from dataclasses import dataclass

import cv2
import numpy as np
import torch
from torch.nn import functional as F


def blur(x, s):
    k = int(6 * s) | 1
    g = torch.arange(k, device=x.device) - k // 2
    g = torch.exp(-(g**2) / (2 * s * s))
    g = (g / g.sum()).float()
    c = x.shape[1]
    x = F.pad(x, (k // 2,) * 4, mode="replicate")
    x = F.conv2d(x, g.view(1, 1, 1, k).expand(c, 1, 1, k), groups=c)
    return F.conv2d(x, g.view(1, 1, k, 1).expand(c, 1, k, 1), groups=c)


def grow(m, r):
    k = 2 * r + 1
    horizontal = F.max_pool2d(m, (1, k), 1, (0, r))
    return F.max_pool2d(horizontal, (k, 1), 1, (r, 0))


def shrink(m, r):
    return -grow(-m, r)


@dataclass
class Geometry:
    face: np.ndarray
    hands: np.ndarray
    confidence: np.ndarray
    normals: np.ndarray
    x0: int
    start: int

    @classmethod
    def load(cls, tracks, normals, size, fps):
        w, h = size
        with np.load(tracks) as t, np.load(normals) as z:
            start = int(t["start"])
            if start < 0 or start != int(z["start"]):
                raise ValueError("Track and normal start frames disagree")
            if "width" in t and (int(t["width"]) != w or str(t["fps"]) != str(fps)):
                raise ValueError("Tracking resolution or frame rate mismatch")
            x0 = int(z["x0"])
            if int(z["size"]) != h or x0 < 0 or x0 + h > w:
                raise ValueError("Normal crop falls outside the source")
            return cls(t["face"], t["hand"], t["hconf"], z["n"], x0, start)

    def validate(self, count):
        if (
            count <= 0
            or min(map(len, (self.face, self.hands, self.confidence, self.normals)))
            < count
        ):
            raise ValueError("Insufficient tracking or normal frames")
        if (
            self.face.ndim != 3
            or self.face.shape[1] < 468
            or self.face.shape[2] != 2
            or self.hands.shape[1:] != (2, 21, 2)
            or self.confidence.shape[1:] != (2,)
            or self.normals.ndim != 4
            or self.normals.shape[-1] != 3
        ):
            raise ValueError("Unexpected landmark or normal dimensions")
        q = self.confidence[:count]
        if (
            not np.all((q >= 0) & (q <= 1))
            or not np.isfinite(self.hands[:count][q > 0]).all()
        ):
            raise ValueError("Invalid hand tracks")
        if not np.isfinite(self.face[:count]).all():
            raise ValueError("Missing face track")

    def surface(self, i, like):
        h, _w = like.shape[-2:]
        n = torch.as_tensor(self.normals[i], dtype=torch.float32, device=like.device)
        if not torch.isfinite(n).all():
            raise ValueError(f"Invalid normals at frame {self.start + i}")
        crop = F.interpolate(
            n.permute(2, 0, 1)[None], size=(h, h), mode="bilinear", align_corners=False
        )
        field = torch.zeros_like(like)
        field[:, 2] = 1
        field[:, :, :, self.x0 : self.x0 + h] = crop
        return field


OVAL = [
    10,
    338,
    297,
    332,
    284,
    251,
    389,
    356,
    454,
    323,
    361,
    288,
    397,
    365,
    379,
    378,
    400,
    377,
    152,
    148,
    176,
    149,
    150,
    136,
    172,
    58,
    132,
    93,
    234,
    127,
    162,
    21,
    54,
    103,
    67,
    109,
]
JAW = [
    454,
    323,
    361,
    288,
    397,
    365,
    379,
    378,
    400,
    377,
    152,
    148,
    176,
    149,
    150,
    136,
    172,
    58,
    132,
    93,
    234,
]
LIPS = [
    61,
    146,
    91,
    181,
    84,
    17,
    314,
    405,
    321,
    375,
    291,
    409,
    270,
    269,
    267,
    0,
    37,
    39,
    40,
    185,
]
EYES = [
    [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246],
    [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466],
]
BROWS = [
    [70, 63, 105, 66, 107, 55, 65, 52, 53, 46],
    [300, 293, 334, 296, 336, 285, 295, 282, 283, 276],
]


@dataclass
class Masks:
    face: torch.Tensor
    exclude: torch.Tensor
    skin: torch.Tensor
    feather: torch.Tensor
    color: torch.Tensor
    light: torch.Tensor
    protected: torch.Tensor
    fabric: torch.Tensor | None = None


def regions(geometry, i, fg, a, *, fabric=False):
    h, w = a.shape[-2:]

    def poly(pts, hull=False):
        m = np.zeros((h, w), np.uint8)
        p = pts.astype(np.int32)
        cv2.fillPoly(m, [cv2.convexHull(p) if hull else p], 1)
        return torch.as_tensor(m, device=a.device, dtype=a.dtype)[None, None]

    face = geometry.face[i]
    fm = poly(face[OVAL])
    if cv2.contourArea(face[OVAL].astype(np.float32)) < 1 or not fm.any():
        raise ValueError(f"Empty face mask at frame {geometry.start + i}")
    prot = torch.maximum(
        poly(face[LIPS], True), torch.maximum(*(poly(face[idx], True) for idx in EYES))
    )
    protected = prot
    ft = grow(
        torch.maximum(prot, torch.maximum(*(poly(face[idx], True) for idx in BROWS))), 4
    )
    prot = torch.maximum(prot, blur(grow(prot, 2), 2).clamp(0, 1))
    jaw = face[JAW]
    low = jaw + (jaw.mean(0) - jaw) * 0.1 + (face[152] - face[10]) * 0.60
    neck = poly(np.concatenate([jaw, low[::-1]]))
    zone = torch.maximum(grow(fm, 40), neck) * (1 - fm)
    hm, hc = torch.zeros_like(fm), torch.zeros_like(fm)
    for pts, c in zip(geometry.hands[i], geometry.confidence[i]):
        if c > 0:
            m = grow(poly(pts, True), 16)
            hm = torch.maximum(hm, m * min(1.0, float(c) * 4))
            hc = torch.maximum(hc, m * float(c))
    # Color only separates clothing and accessories in the outer zones.
    b, g, r = blur(fg, 2).split(1, dim=1)
    tone = (
        ((r / g.clamp_min(1e-3) - 1.02) / 0.06).clamp(0, 1)
        * ((r / b.clamp_min(1e-3) - 1.04) / 0.08).clamp(0, 1)
        * ((r - 0.05) / 0.05).clamp(0, 1)
    )
    soft = torch.maximum(fm, torch.maximum(zone, hm) * blur(tone, 2)) * (
        (a - 0.3) / 0.4
    ).clamp(0, 1)
    confidence = blur(torch.maximum(torch.maximum(fm, zone), hc), 3).clamp(0, 1) * (
        1 - prot
    )
    feather = torch.maximum(blur(grow(soft, 3), 3).clamp(0, 1), soft)
    eligible = None
    if fabric:
        # Conservative protection for this presenter's hands, watch, neck,
        # microphone, central badge and lanyard. Scale the bands with face width.
        width = float(np.ptp(face[OVAL, 0]))
        center = float(jaw[:, 0].mean())
        x = (torch.arange(w, device=a.device) - center).abs()
        y = torch.arange(h, device=a.device)[:, None]

        hair = ((float(face[10, 1]) + 0.28 * width - y) / (0.16 * width)).clamp(0, 1)
        side = ((x / width - 0.58) / 0.35).clamp(0, 1)
        shoulder = ((y - float(face[152, 1]) + 0.12 * width) / (0.25 * width)).clamp(
            0, 1
        )
        allowed = torch.maximum(hair, side * shoulder)
        eligible = (
            allowed.float()[None, None]
            * (
                1
                - blur(grow(hm, round(width * 0.24)), max(1.0, width * 0.055)).clamp(
                    0, 1
                )
            )
            * (1 - hm)
            * (1 - fm)
            * (1 - neck)
        )
    return Masks(
        fm,
        ft,
        soft,
        feather,
        soft * confidence,
        (2 * blur(soft, 6) - 1).clamp(0, 1) * confidence,
        protected,
        eligible,
    )
