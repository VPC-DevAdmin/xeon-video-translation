"""Directional edge scattering on dark material and bounded diffuse skin tint."""

from dataclasses import dataclass

import torch
from torch.nn import functional as F

from . import light
from .geometry import blur


@dataclass
class Response:
    direction: torch.Tensor
    source: torch.Tensor
    diffuse: torch.Tensor
    strength: float
    bounce: torch.Tensor | None = None

    @classmethod
    def from_hdr(cls, image, profile, direction):
        device = direction.device
        y = light.luminance(image, device)
        rays, weights = light.directions_for(profile, *y.shape, device)
        # Match the display plate white balance. Scale channels together when
        # clipping the direct source for the diffuse estimate.
        rgb = torch.as_tensor(image, device=device) * y.new_tensor(
            profile.balance[::-1]
        )
        cap = 50 * y.median()
        diffuse = rgb * (cap / y.clamp_min(1e-8)).clamp_max(1)[..., None]
        sh = torch.stack(
            [light.project(c, rays, weights) for c in diffuse.unbind(-1)], 1
        )
        # Chromaticity of the incident light in a cone around the dominant ray.
        # For diffuse rooms this cone can contain very little energy.
        cone = ((rays @ direction) - 0.98).clamp_min(0) * weights
        color = (rgb * cone[..., None]).sum((0, 1))
        color = (color / color.amax().clamp_min(1e-8)).clamp(0, 1)
        # Fade out for frontal sources. A source behind the subject has negative Z.
        strength = 0.085 * min(1.0, max(0.0, (0.18 - float(direction[2])) / 1.1))
        return cls(direction, color, sh, strength)

    def rim(self, body, alpha, normals, eligible):
        if self.bounce is not None:
            sky, ground = self.bounce[:, :, None, None].unbind(0)
            up = (blur(normals[:, 1:2], 10).clamp(-1, 1) + 1) * 0.5
            body = body * (1 + torch.lerp(ground, sky, up) * eligible * alpha)
        if self.strength == 0:
            return body
        # Estimate the outward silhouette normal from current-frame coverage.
        # No external dilation, screen-space trailing or uniform edge stroke.
        soft = blur(alpha, 6)
        gy, gx = torch.gradient(soft, dim=(-2, -1))
        dx, dy = self.direction[:2]
        facing = (-gx * dx + gy * dy) / (gx.square() + gy.square() + 1e-6).sqrt()
        facing = (facing / (dx.square() + dy.square()).sqrt().clamp_min(0.2)).clamp(
            0, 1
        )
        # Use the image-plane projection of the surface normal near the contour.
        n = F.normalize(blur(normals * alpha, 5), dim=1)
        slope = (n[:, :1] * dx + n[:, 1:2] * dy).clamp(0, 1)
        edge = ((1 - soft) * 2).clamp(0, 1)
        energy = edge * facing.square() * (0.50 + 0.50 * slope) * self.strength
        # Limit to opaque dark material, modulate by local texture and keep
        # skin, the watch, badge and moving hands out of the pass.
        intensity = body.mean(1, keepdim=True)
        dark = ((0.25 - intensity) / 0.17).clamp(0, 1)
        texture = ((intensity + 0.008) / (blur(intensity, 3) + 0.008)).clamp(0.6, 1.4)
        mask = blur(eligible, 3) * eligible * dark * texture * alpha
        return body + self.source[None, :, None, None] * energy * mask

    def tint(self, basis):
        # Return gain offsets for temporal filtering with the G10 fields.
        rgb = (basis @ self.diffuse).clamp_min(0)
        y = rgb @ rgb.new_tensor([0.0722, 0.7152, 0.2126])
        relative = rgb / y[..., None].clamp_min(1e-6)
        offset = ((relative - 1) * 0.30).clamp(-0.15, 0.15)
        return torch.where((y > 1e-6)[..., None], offset, 0.0).permute(2, 0, 1)[None]
