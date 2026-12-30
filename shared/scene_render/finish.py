"""One lighting solution in source coordinates, then one lens and one camera finish."""

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from . import coherence, optics, relight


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
    daylight_balance: float = 0.0
    navy_detail: float = 0.0
    fabric_top: float = 0.0
    plate_detail: float = 0.0

    bicubic: float = 0.0
    temporal_detail: float = 0.0
    local_contrast: float = 0.0
    material_light: float = 0.0
    camera_finish: float = 0.0

    sky_light: float = 0.0
    material_shadows: float = 0.0
    reconstruction: float = 0.0
    optical_match: float = 0.0
    shot_calibration: float = 0.0

    stable_materials: float = 0.0
    shared_sensor: float = 0.0
    stable_edges: float = 0.0
    face_light: float = 0.0
    supported_texture: float = 0.0
    cloth_depth: float = 0.0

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
            or not 0 <= self.daylight_balance <= 1
            or not 0 <= self.navy_detail <= 1
            or not 0 <= self.fabric_top < 1
            or not 0 <= self.plate_detail <= 1
            or not 0.8 <= self.contrast <= 1.2
            or self.bicubic not in (0, 1)
            or not all(
                0 <= x <= 1
                for x in (
                    self.temporal_detail,
                    self.local_contrast,
                    self.material_light,
                    self.camera_finish,
                    self.sky_light,
                    self.material_shadows,
                    self.reconstruction,
                    self.optical_match,
                    self.shot_calibration,
                    self.stable_materials,
                    self.shared_sensor,
                    self.stable_edges,
                    self.face_light,
                    self.supported_texture,
                    self.cloth_depth,
                )
            )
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
        # Optional source-space treatment after native recovery, before speech
        # edits and lighting. The original still drives masks and history.
        self.source_filter = None
        h, w = self.shape = shape
        self.env = None
        self.history = (
            coherence.History()
            if (
                profile.stable_materials
                or profile.stable_edges
                or profile.face_light
                or profile.supported_texture
                or profile.cloth_depth
            )
            else None
        )
        self.resize = tuple(round(v * profile.scale) for v in shape)
        if not (-self.resize[0] < profile.y < h and -self.resize[1] < profile.x < w):
            raise ValueError("Presenter outside frame")
        self.rows = torch.linspace(0, 1, h, device=device)[None, :, None]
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

    def daylight(self, original):
        """Balance diffuse booth light on skin using broad, source-only samples."""
        low = blur(F.avg_pool2d(original, 8, 8), 5)
        r, g, b = low.split(1)
        skin = ((r - g - 0.004) / 0.045).clamp(0, 1) * ((r - b + 0.012) / 0.057).clamp(
            0, 1
        )
        skin *= ((r - 0.04) / 0.10).clamp(0, 1)
        # Roll off the broad overhead hotspot, leave fine skin texture intact.
        value = (low * self.weights).sum(0, keepdim=True)
        ev = 0.11 - 0.36 * ((value - 0.20) / 0.29).clamp(0, 1)
        white = low.new_tensor([1.155, 0.94, 0.915])[:, None, None]
        gain = 1 + blur(skin) * self.p.daylight_balance * (white * torch.exp2(ev) - 1)
        return F.interpolate(
            gain[None], self.shape, mode="bilinear", align_corners=False
        )[0]

    def fabric(self, rgb, alpha, nx, ny):
        """Shape navy cloth from the measured normals and its recorded weave."""
        low = blur(rgb, 5)
        r, _g, b = low.split(1)
        y = (rgb * self.weights).sum(0, keepdim=True)
        base = (low * self.weights).sum(0, keepdim=True)
        navy = ((b - r - 0.002) / 0.009).clamp(0, 1)
        navy *= ((0.085 - base) / 0.042).clamp(0, 1) * ((base - 0.008) / 0.011).clamp(
            0, 1
        )
        # Avoid boosting matte edges, highlights, the lanyard and seam outlines.
        inside = -F.max_pool2d(-alpha, 9, 1, 4)
        peak = F.max_pool2d(y, 7, 1, 3)
        keep = blur(navy * ((0.135 - peak) / 0.07).clamp(0, 1)) * inside
        # A calibrated lower bound keeps hair and eye shadows completely out
        # of the fabric treatment for this locked shot. Fade in over the shoulder.
        if self.p.fabric_top:
            keep *= ((self.rows - self.p.fabric_top) / 0.055).clamp(0, 1)
        weave = (y - blur(y)) / (base + 0.008)
        texture = (1.65 * (1 - 0.22 * self.p.bicubic) * weave).clamp(-0.36, 0.48)
        sky = (0.36 * ny - 0.14 * nx - 0.088).clamp(-0.24, 0.38)
        if self.p.stable_materials:
            strength = self.p.stable_materials
            keep = self.history.stabilize("navy", keep, 0.62 * strength, 0.16) * inside
            sky = self.history.stabilize("fold_light", sky, 0.62 * strength, 0.07)
            texture *= 1 - strength * (0.19 + 0.30 * self.history.motion)
        return rgb * (
            1 + self.p.navy_detail * keep * (torch.exp2(sky) * (1 + texture) - 1)
        )

    def plate(self, bg):
        """Match the near brickwork and ground while preserving the far focus plane."""
        p = self.p
        far = self.depth if self.depth is not None else 0.0
        y = (bg * self.weights).sum(0, keepdim=True)
        # Recover mid-scale structure from the moving plate, never from a still.
        coarse = blur(F.avg_pool2d(y, 4, 4), 5)
        coarse = F.interpolate(
            coarse[None], self.shape, mode="bilinear", align_corners=False
        )[0]
        floor = ((self.rows - 0.58) / 0.21).clamp(0, 1)
        contrast = ((y - coarse) / (coarse + 0.06)).clamp(-0.49, 0.49)
        relief = contrast * (0.10 + 0.79 * floor)
        # Let the lit brick return some warmth. Keep the distant sky neutral.
        tint = y.new_tensor([0.125, 0.058, 0.026])[:, None, None]
        adjust = (tint + relief) * (1 - far) - 0.058 * far
        # Preserve the focus falloff on brick. Open up the paving detail
        # independently, with only a small change at the bridge.
        focus = p.focus * (1 - p.plate_detail * (0.30 * floor + 0.13 * far))
        return bg * (1 + p.plate_detail * adjust), focus

    def light(self, rgb, alpha, bg, normals, spill, original, surfaces):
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
        if p.material_light:
            gain *= optics.material_gain(
                original,
                alpha,
                self.weights,
                self.rows,
                nx,
                ny,
                tint(left),
                tint(wall),
                p.material_light,
            )
        if p.sky_light:
            gain *= surfaces.daylight(nx, ny, left, wall, p.sky_light)
        if p.face_light:
            gain *= surfaces.face_light(nx, ny, self.history, p.face_light)
        if p.cloth_depth:
            gain *= surfaces.cloth_depth(original, nx, ny, self.history, p.cloth_depth)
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
        if p.navy_detail:
            rgb = self.fabric(rgb, alpha, nx, ny)
        if p.material_shadows:
            rgb = surfaces.shadows(rgb, nx, ny, p.material_shadows)
        return rgb * gain

    def focus_background(self, bg):
        p = self.p
        focus = p.focus
        if p.plate_detail:
            bg, focus = self.plate(bg)
        if p.focus:
            mid = blur(bg)
            if self.depth is not None:
                mid = torch.lerp(mid, blur(mid, 7), self.depth)
            bg = torch.lerp(bg, mid, focus)
        if p.optical_match:
            bg = relight.lens(bg, self.depth, self.rows, p.optical_match)
        return bg

    def finish_noise(self, noise, layer_alpha, x, y):
        return noise

    def refine_alpha(self, source, alpha):
        return alpha

    def expose_frame(self, composite, index):
        return composite

    @torch.inference_mode()
    def frame(
        self, src, mask, plate, normals, tiles, index, detail=None, reconstruction=None
    ):
        p = self.p
        h, w = self.shape
        source = self.tensor(src)
        rgb = linear(source)
        bg = linear(self.tensor(plate))
        alpha = self.tensor(mask)
        if self.history is not None:
            self.history.begin(src, index, alpha)
        if p.stable_edges:
            alpha = coherence.matte(
                self.history, source, alpha, self.rows, p.stable_edges
            )
        alpha = self.refine_alpha(source, alpha)
        spill = self.spill_gain(rgb) if p.skin_spill else None
        daylight = self.daylight(rgb) if p.daylight_balance else None
        surfaces = None
        if (
            p.sky_light
            or p.material_shadows
            or p.reconstruction
            or p.shot_calibration
            or p.stable_materials
            or p.face_light
            or p.supported_texture
            or p.cloth_depth
        ):
            surfaces = relight.Surfaces(rgb, alpha, self.weights, self.rows)
        if p.stable_materials:
            surfaces.cloth = self.history.stabilize(
                "cloth", surfaces.cloth, 0.62 * p.stable_materials, 0.18
            )
            surfaces.hair = self.history.stabilize(
                "hair", surfaces.hair, 0.47 * p.stable_materials, 0.13
            )
            surfaces.shoulder = surfaces.cloth * (
                1 - relight.ramp(self.rows, 0.49, 0.16)
            )
        original = rgb.clone() if p.material_light or p.cloth_depth else None
        if p.temporal_detail or p.supported_texture:
            if detail is None or detail.shape != self.shape or detail.dtype != np.int8:
                raise ValueError("Expected native-grid detail")
            delta = torch.as_tensor(detail.copy(), device=self.device)[None].float() / (
                16 * 255
            )
            extra = 0.0
            if p.supported_texture:
                extra = surfaces.texture(
                    source, delta, self.history, p.supported_texture
                )
            if p.stable_materials:
                delta *= 1 - p.stable_materials * (
                    0.22 + 0.42 * self.history.motion
                ) * (surfaces.cloth + 0.5 * surfaces.hair)
            source = (
                source + p.temporal_detail * optics.inside(alpha, 4) * delta + extra
            ).clamp(0, 1)
        if p.reconstruction:
            if (
                reconstruction is None
                or reconstruction.shape != self.shape
                or reconstruction.dtype != np.int8
            ):
                raise ValueError("Expected native-grid reconstruction")
            correction = torch.as_tensor(reconstruction.copy(), device=self.device)[
                None
            ].float() / (16 * 255)
            source = surfaces.recover(source, correction, p.reconstruction)
        if self.source_filter is not None:
            source = self.source_filter(index, source)
        if (
            p.temporal_detail
            or p.reconstruction
            or p.supported_texture
            or self.source_filter is not None
        ):
            rgb = linear(source)
        for rect, tile in tiles:
            apply_tile(rgb, rect, tile)
        fg = self.light(rgb, alpha, bg, normals, spill, original, surfaces)
        if daylight is not None:
            fg *= daylight
        if p.local_contrast:
            fg = optics.local_contrast(fg, alpha, self.weights, p.local_contrast)
        if p.shot_calibration:
            fg = surfaces.calibration(fg, p.shot_calibration)
        if p.optical_match:
            if self.depth is None:
                raise ValueError("Optical matching requires a depth map")
            fg = relight.edge_response(
                fg, alpha, self.weights, self.rows, p.optical_match
            )
        if p.stable_edges:
            fg = coherence.edge_color(fg, alpha, p.stable_edges)
        rgba = torch.cat((fg * alpha, alpha))
        if p.scale != 1:
            rgba = F.interpolate(
                rgba[None],
                self.resize,
                mode="bicubic" if p.bicubic else "bilinear",
                align_corners=False,
                antialias=True,
            )[0]
            if p.bicubic:
                a = rgba[3:].clamp(0, 1)
                rgba = torch.cat((torch.minimum(rgba[:3].clamp_min(0), a), a))
        if p.stable_materials:
            rgba = coherence.weave_contrast(
                self.history, rgba, surfaces.cloth, self.weights, p.stable_materials
            )
        bg = self.focus_background(bg)
        x, y = p.x, p.y
        u, v = max(0, -x), max(0, -y)
        dst = bg[:, max(y, 0) : y + self.resize[0], max(x, 0) : x + self.resize[1]]
        layer = rgba[:, v : v + dst.shape[1], u : u + dst.shape[2]]
        placed = (
            coherence.contact(layer, dst, p.stable_edges)
            if p.stable_edges
            else layer[:3]
        )
        dst.mul_(1 - layer[3:]).add_(placed)
        # Shared luminance curve with fixed middle grey and bounded highlights.
        if p.contrast != 1:
            l = (bg * self.weights).sum(0, keepdim=True).clamp_min(0.0001)
            bg *= 1 + (p.contrast - 1) * (l - 0.18) / (l + 0.18) * (1 - l)
        if p.camera_finish:
            bg = optics.photographic(bg, self.weights, p.camera_finish)
        if p.shared_sensor:
            bg = coherence.camera_response(bg, self.weights, p.shared_sensor)
        out = camera(self.expose_frame(bg, index)) * 255
        if p.grain:
            generator = torch.Generator(device=self.device).manual_seed(7919 + index)
            amplitude = p.grain
            if p.camera_finish:
                value = (out * self.weights).sum(0, keepdim=True) / 255
                amplitude *= 1 + p.camera_finish * (3.6 * value * (1 - value) - 0.32)
            if p.shot_calibration:
                # Keep the plate grain unchanged and reduce presenter noise.
                grain_gain = out.new_ones((1, h, w))
                grain_gain[
                    :, max(y, 0) : y + self.resize[0], max(x, 0) : x + self.resize[1]
                ] -= 0.32 * p.shot_calibration * layer[3:]
                amplitude = amplitude * grain_gain
            noise = (
                torch.randn((1, h, w), device=self.device, generator=generator)
                * amplitude
            )
            if p.shared_sensor:
                generator.manual_seed(7919 + index)
                unified = coherence.sensor_noise(
                    out, self.weights, p.grain, p.shared_sensor, generator
                )
                noise = torch.lerp(noise, unified, p.shared_sensor)
            out += self.finish_noise(noise, layer[3:], max(x, 0), max(y, 0))
        return (
            out.round().clamp(0, 255).byte().permute(1, 2, 0).contiguous().cpu().numpy()
        )
