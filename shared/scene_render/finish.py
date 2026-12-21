"""One lighting solution in source coordinates, then one lens and one camera finish."""

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class Profile:
    scale: float
    x: int
    y: int
    exposure: float = 0.0
    key: float = 0.0
    overhead: float = 0.0
    bounce: float = 0.0
    blue_spill: float = 0.0
    skin_spill: float = 0.0
    focus: float = 0.0
    grain: float = 0.0
    contrast: float = 1.0

    def __post_init__(self):
        if (
            not all(math.isfinite(x) for x in vars(self).values())
            or not 0.1 <= self.scale <= 1
            or type(self.x) != int
            or type(self.y) != int
            or max(abs(self.exposure), abs(self.key), abs(self.overhead)) > 1
            or not 0 <= self.skin_spill <= 1
            or not 0 <= self.blue_spill <= 1
            or not 0 <= self.focus <= 1
            or not 0 <= self.bounce <= 1
            or not 0.8 <= self.contrast <= 1.2
            or not 0 <= self.grain <= 3
        ):
            raise ValueError("Invalid scene calibration")


def linear(v):
    return torch.where(v < 0.081, v / 4.5, ((v + 0.099) / 1.099) ** (1 / 0.45))


def camera(x):
    x = x.clamp(0, 1)
    return torch.where(x < 0.018, x * 4.5, 1.099 * x**0.45 - 0.099)


def blur(x, k=3):
    return F.avg_pool2d(x, k, 1, k // 2, count_include_pad=False)


def apply_tile(rgb, rect, tile):
    x, y, w, h = map(int, rect)
    if (
        min(x, y) < 0
        or min(w, h) <= 0
        or y + h > rgb.shape[-2]
        or x + w > rgb.shape[-1]
        or tile.shape != (4, h, w)
        or tile.dtype != np.uint8
        or tile[3].max() != 255
    ):
        raise ValueError("Invalid speech tile or missing mouth core")
    values = torch.as_tensor(tile, device=rgb.device).float() / 255
    rgb[:, y : y + h, x : x + w].lerp_(linear(values[:3]), values[3:])


class Finish:
    def __init__(self, profile, shape, device, depth=None):
        self.p = profile
        self.device = device
        h, w = self.shape = shape
        self.env = None
        self.resize = tuple(round(v * profile.scale) for v in shape)
        if not (-self.resize[0] < profile.y < h and -self.resize[1] < profile.x < w):
            raise ValueError("Presenter outside frame")
        self.depth = None
        if depth is not None:
            if depth.shape != shape or depth.dtype != np.uint8:
                raise ValueError("Use native resolution uint8 defocus map")
            self.depth = torch.as_tensor(depth, device=device)[None].float() / 255
        self.weights = torch.tensor([0.2126, 0.7152, 0.0722], device=device)[
            :, None, None
        ]

    def tensor(self, image):
        return (
            torch.as_tensor(image.copy(), device=self.device).permute(2, 0, 1).float()
            / 255
        )

    def spill_gain(self, original):
        # Estimate reflected booth blue on the original recording. Low-pass
        # the correction only. Sample neither translated teeth nor moving lips.
        low = blur(F.avg_pool2d(original, 8, 8))
        r, g, b = low.split(1)
        skin = ((r - g - 0.005) / 0.04).clamp(0, 1) * ((r - 0.04) / 0.09).clamp(0, 1)
        excess = ((b - 0.82 * g) / b.clamp_min(0.02)).clamp(0, 0.39)
        amount = blur(skin * excess) * self.p.skin_spill
        return F.interpolate(
            amount[None], self.shape, mode="bilinear", align_corners=False
        )[0]

    def light(self, rgb, alpha, bg, normals, spill):
        p = self.p
        h, w = self.shape
        # One smooth gain over eyes, mouth, hands and clothing. Only sampled
        # illumination has history. No temporal averaging of presenter pixels.
        samples = F.adaptive_avg_pool2d(bg, (3, 3))
        self.env = samples if self.env is None else torch.lerp(self.env, samples, 0.08)
        left = self.env[:, 0, 0, None, None]
        wall = self.env[:, 1, -1, None, None]

        def tint(c):
            return (c / c.mean().clamp_min(0.005) - 1).clamp(-0.35, 0.35)

        nx = ny = rgb.new_zeros(1, 1, 1)
        if normals is not None:
            x0, n = normals
            n = torch.as_tensor(n.copy(), device=self.device).permute(2, 0, 1).float()
            n = F.interpolate(
                blur(n)[None, :2], (h, h), mode="bilinear", align_corners=False
            )[0]
            nx, ny = F.pad(n, (x0, w - x0 - h)).clamp(-1, 1).split(1)
        stops = (p.exposure - p.key * nx + p.overhead * ny).clamp(-0.65, 0.65)
        gain = torch.exp2(stops) * (
            1 + p.bounce * torch.lerp(tint(left), tint(wall), 0.5 + 0.5 * nx)
        )
        # Remove only blue contamination close to the matte boundary. Do not
        # desaturate navy fabric, lanyard printing or watch faces in the core.
        if p.blue_spill:
            edge = 1 + F.max_pool2d(-alpha, 7, 1, 3)
            excess = (rgb[2:] - 1.24 * rgb[1:2] - 0.009).clamp_min(0)
            rgb[2:] -= p.blue_spill * edge * excess
        if spill is not None:
            # Keep luminance fixed as the blue component falls.
            delta = rgb[2:] * spill
            rgb[2:] -= delta
            rgb[1:2] += delta * (0.0722 / 0.7152)
        return rgb * gain

    @torch.inference_mode()
    def frame(self, src, mask, plate, normals, tiles, index):
        p = self.p
        h, w = self.shape
        rgb = linear(self.tensor(src))
        bg = linear(self.tensor(plate))
        alpha = self.tensor(mask)
        spill = self.spill_gain(rgb) if p.skin_spill else None
        for rect, tile in tiles:
            apply_tile(rgb, rect, tile)
        fg = self.light(rgb, alpha, bg, normals, spill)
        rgba = torch.cat((fg * alpha, alpha))
        if p.scale != 1:
            rgba = F.interpolate(
                rgba[None],
                self.resize,
                mode="bilinear",
                align_corners=False,
                antialias=True,
            )[0]
        if p.focus:
            mid = blur(bg)
            if self.depth is not None:
                mid = torch.lerp(mid, blur(mid, 7), self.depth)
            bg = torch.lerp(bg, mid, p.focus)
        x, y = p.x, p.y
        u, v = max(0, -x), max(0, -y)
        dst = bg[:, max(y, 0) : y + self.resize[0], max(x, 0) : x + self.resize[1]]
        layer = rgba[:, v : v + dst.shape[1], u : u + dst.shape[2]]
        dst.mul_(1 - layer[3:]).add_(layer[:3])
        # Shared luminance curve with fixed middle grey and bounded highlights.
        if p.contrast != 1:
            l = (bg * self.weights).sum(0, keepdim=True).clamp_min(0.0001)
            bg *= 1 + (p.contrast - 1) * (l - 0.18) / (l + 0.18) * (1 - l)
        out = camera(bg) * 255
        if p.grain:
            generator = torch.Generator(device=self.device).manual_seed(7919 + index)
            out += (
                torch.randn((1, h, w), device=self.device, generator=generator)
                * p.grain
            )
        return (
            out.round().clamp(0, 255).byte().permute(1, 2, 0).contiguous().cpu().numpy()
        )
