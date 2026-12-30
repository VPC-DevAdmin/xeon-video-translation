"""Shot-level skin fit and motion-compensated E/G10 correction fields."""

import math
import warnings

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from . import refine
from .composite import linear, luma
from .geometry import blur, regions, shrink


def basis(n):
    x, y, z = n.unbind(-1)
    return torch.stack(
        [
            torch.ones_like(x),
            y,
            z,
            x,
            x * y,
            y * z,
            3 * z * z - 1,
            x * z,
            x * x - y * y,
        ],
        -1,
    )


def read_hdr(path):
    image = cv2.imread(str(path), cv2.IMREAD_ANYDEPTH | cv2.IMREAD_COLOR)
    if (
        image is None
        or image.dtype != np.float32
        or image.shape[1] != 2 * image.shape[0]
    ):
        raise ValueError("Lighting needs a linear 2:1 HDR panorama")
    if image.shape[1] > 2048:
        image = cv2.resize(image, (2048, 1024), interpolation=cv2.INTER_AREA)
    return image


def directions_for(profile, h, w, device):
    """Mirrored v360 camera rays and solid-angle weights without the constant factor."""
    el = (math.pi / 2 - math.pi * (torch.arange(h, device=device) + 0.5) / h)[
        :, None
    ].expand(h, w)
    az = (
        2 * math.pi * (torch.arange(w, device=device) + 0.5) / w
        - math.radians(profile.yaw)
    )[None, :]
    # Mirrored v360 view. X points right, Y up, Z toward the camera.
    pitch = math.radians(profile.pitch)
    s, c = math.sin(pitch), math.cos(pitch)
    x, y_up, z = el.cos() * az.sin(), el.sin(), el.cos() * az.cos()
    directions = torch.stack([x, y_up * c + z * s, z * c - y_up * s], -1)
    return directions, el.cos()


def project(y, directions, weights):
    h, w = y.shape
    integral = (basis(directions) * (y * weights)[..., None]).sum((0, 1)) * (
        2 * math.pi**2 / (h * w)
    )
    norm = y.new_tensor(
        [0.282095] + [0.488603] * 3 + [1.092548] * 2 + [0.315392, 1.092548, 0.546274]
    )
    lambert = y.new_tensor([math.pi] + [2 * math.pi / 3] * 3 + [math.pi / 4] * 5)
    # Include normalization for both projection and evaluation.
    return integral * norm.square() * lambert


def luminance(image, device):
    y = torch.from_numpy(image @ np.array([0.0722, 0.7152, 0.2126], np.float32)).to(
        device
    )
    if not torch.isfinite(y).all() or y.median() <= 0:
        raise ValueError("Unusable HDR light levels")
    return y


def panorama(path, profile, device):
    """Project linear BGR irradiance onto nine diffuse spherical harmonics."""
    y = luminance(read_hdr(path), device)
    return project(
        y.clamp(0, 50 * float(y.median())), *directions_for(profile, *y.shape, device)
    )


def blue_ratio(src, valid):
    return blur(src[:, :1] * valid, 12) / blur(src[:, 1:2] * valid, 12).clamp_min(1e-4)


def fit(samples, geo, env):
    ratios, points, values = [], [], []
    for i, fg, a in samples:
        m = regions(geo, i, fg, a)
        src = linear(fg)
        lum = luma(src)
        valid = (
            shrink(m.face, 6)
            * (1 - m.exclude)
            * shrink((a > 0.97).float(), 4)
            * (lum < 0.80)
            * (lum > 0.03)
        )
        ratios.append(blue_ratio(src, valid)[valid > 0.5][::53])
        if env is not None:
            support = blur(valid, 10)
            select = ((valid > 0.5) & (support > 0.6))[0, 0]
            surface = F.normalize(blur(geo.surface(i, fg) * valid, 10), dim=1)
            points.append(surface[0].permute(1, 2, 0)[select][::23])
            avg = blur(lum * valid, 10) / support.clamp_min(0.001)
            values.append(avg[0, 0][select][::23].clamp_min(0.0001).log2())
    ratios = torch.cat(ratios)
    if len(ratios) < 32 or (env is not None and sum(map(len, values)) < 2000):
        warnings.warn("Insufficient skin samples. Using locked skin for this shot.")
        return None
    ref = ratios.quantile(0.35)
    if env is None:
        return Correction(ref)
    x = basis(torch.cat(points))
    y = torch.cat(values)
    reg = 0.02 * len(y) * torch.eye(9, device=y.device)
    reg[0, 0] = 0
    source = torch.linalg.solve(x.T @ x + reg, x.T @ y)
    # Remove mean exposure. Only replace the directional component.
    offset = (scene(x, env) - x @ source).mean()
    if not torch.isfinite(offset):
        warnings.warn("Unstable lighting fit. Using locked skin for this shot.")
        return None
    return Correction(ref, env, source, offset, (x @ source).mean())


def scene(x, env):
    return (x @ env).clamp_min(0.05 * env[0]).log2()


class Correction:
    def __init__(self, ref, env=None, source=None, offset=None, mean=None):
        self.mean = mean
        self.ref, self.env, self.source, self.offset = ref, env, source, offset
        self.dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        self.history = None

    def stabilize(self, fields, raw, fg, skin):
        h, w = raw.shape[:2]
        size = (max(32, w // 4), max(32, h // 4))
        gray = cv2.resize(
            cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY), size, interpolation=cv2.INTER_AREA
        )
        if self.history is not None:
            flow = self.dis.calc(gray, self.gray, None)
            flow = F.interpolate(
                fg.new_tensor(flow).permute(2, 0, 1)[None],
                size=(h, w),
                mode="bilinear",
                align_corners=False,
            )
            x, y = flow[0]
            grid = torch.stack(
                [
                    (self.x + x * w / size[0]) * 2 / (w - 1) - 1,
                    (self.y + y * h / size[1]) * 2 / (h - 1) - 1,
                ],
                -1,
            )
            warped = F.grid_sample(self.history, grid[None], align_corners=True)
            error = blur((warped[:, :3] - fg).abs().mean(1, keepdim=True), 3)
            weight = 0.6 * torch.exp(-error / 0.04) * warped[:, 3:4].clamp(0, 1)
            fields = torch.lerp(fields, warped[:, 4:], weight)
        else:
            self.x = torch.arange(w, device=fg.device)[None, :]
            self.y = torch.arange(h, device=fg.device)[:, None]
        self.gray = gray
        self.history = torch.cat([fg, skin, fields], 1)
        return fields

    def apply(
        self,
        raw,
        fg,
        normals,
        m,
        *,
        cleanup=False,
        shared=None,
        tint=None,
        delight=False,
    ):
        src = linear(fg)
        lum = luma(src)
        skin = (m.skin > 0.5).float()
        valid = skin * (1 - m.exclude) * (lum < 0.8) * (lum > 0.03)
        ratio = blue_ratio(src, valid)
        gain = (self.ref / ratio.clamp_min(0.0001)).clamp(0.60, 1)
        support = blur(valid, 8)
        gain = torch.where(
            support > 0.05, blur(gain * valid, 8) / support.clamp_min(0.001), 1.0
        )
        fields = gain
        if self.env is not None:
            n = F.normalize(blur(normals * skin, 24), dim=1)
            x = basis(n[0].permute(1, 2, 0))
            room = x @ self.source
            delta = scene(x, self.env) - room - self.offset
            stops = (delta * 0.30).clamp(-0.10, 0.10)
            stops = blur(stops * skin, 8) / blur(skin, 8).clamp_min(0.001)
            fields = torch.cat([gain, stops], 1)
            if cleanup:
                blue, green, unlight = refine.source_fields(
                    src, valid, ratio, self.ref, room[None, None], self.mean, gain
                )
                if delight:
                    blue, green, unlight = refine.selective_delight(
                        src,
                        valid,
                        self.ref,
                        blue,
                        green,
                        unlight,
                        room[None, None],
                        self.mean,
                    )
                fields = torch.cat([blue, stops, green, unlight * m.face], 1)
                if shared is not None:
                    fields = torch.cat([fields, shared], 1)
                    if tint is not None:
                        fields = torch.cat([fields, tint.tint(x)], 1)
        # Only smooth the low-frequency corrections. Always use current source detail.
        fields = self.stabilize(fields, raw, fg, m.skin)
        blue = src[:, :1] * (1 + (fields[:, :1] - 1) * m.color)
        if cleanup:
            green = src[:, 1:2] * (1 + (fields[:, 2:3] - 1) * m.color)
            corrected = torch.cat([blue, green, src[:, 2:]], 1)
        else:
            corrected = torch.cat([blue, src[:, 1:]], 1)
        if tint is not None:
            # Features retain original pixels. Preserve local linear luma before
            # applying the existing stops, even on warm skin and speculars.
            corrected = corrected * (1 + fields[:, 5:8] * m.color)
        corrected = corrected * (lum / luma(corrected).clamp_min(1e-10))
        if self.env is not None:
            stops = fields[:, 1:2].clamp(-0.1, 0.1)
            if cleanup:
                stops = stops + fields[:, 3:4] * blur(m.face, 10)
                if shared is not None:
                    stops = (stops + fields[:, 4:5]).clamp(-0.3, 0.36)
            corrected = corrected * torch.exp2(stops * m.light)
        if cleanup:
            corrected = torch.where(m.protected.bool(), src, corrected)
        return corrected
