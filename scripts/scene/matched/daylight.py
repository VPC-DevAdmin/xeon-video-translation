"""HDR lighting on a fixed prepared plate. The crop does not rotate the lighting."""

import hashlib
import math
from dataclasses import dataclass, replace

import torch
from torch.nn import functional as F

from . import light
from .composite import luma, shade_room
from .geometry import blur


def check_file(path, expected):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError(f"{path} does not match the daylight scene")


def check_camera(scene, profile, size):
    if "archived_camera" in scene:
        # Archived restaurant and sunset used independently rounded FOVs.
        # Bind both angles, size, pose and plate rather than relaxing calibrated cameras.
        if (
            size != (1920, 1080)
            or [profile.yaw, profile.pitch, profile.hfov, profile.vfov]
            != scene["archived_camera"]
        ):
            raise ValueError("Archived camera requires its original projection")
        return
    if [profile.yaw, profile.pitch] != scene["plate_pose"]:
        raise ValueError(
            "Lighting pose differs from the prepared camera. Use the frozen control for A."
        )
    w, h = scene["canvas"]
    x, y, cw, ch = scene["crop"]
    if (
        scene["projection"] != "v360-flat-hflip"
        or (cw, ch) != size
        or not 0 <= x <= w - cw
        or not 0 <= y <= h - ch
    ):
        raise ValueError("Daylight crop or projection mismatch")
    f = h / (2 * math.tan(math.radians(profile.vfov) / 2))
    horizon = h / 2 + f * math.tan(math.radians(profile.pitch)) - y
    if (
        abs(horizon - scene["horizon"]) > 1
        or abs(f - w / (2 * math.tan(math.radians(profile.hfov) / 2))) > 1
    ):
        raise ValueError("Inconsistent daylight camera geometry")


def prepare(scene, profile, args, size):
    check_camera(scene, profile, size)
    if "control" not in scene and (
        args.frozen_light or args.ground_bounce or args.shade
    ):
        raise ValueError("Trees controls require the original Trees profile")
    check_file(args.background, scene["plate_sha256"])
    check_file(args.lighting, scene["lighting_sha256"])
    if scene.get("room"):
        return Restaurant.from_panorama(
            light.read_hdr(args.lighting), profile, args.device
        )
    if args.frozen_light:
        control = scene["control"]
        check_file(args.frozen_light, control["plate_sha256"])
        profile = replace(profile, yaw=control["yaw"], pitch=control["pitch"])
    return Daylight.from_hdr(
        light.read_hdr(args.lighting),
        profile,
        args.device,
        shade=args.shade,
        reflect=args.ground_bounce,
        frozen=bool(args.frozen_light),
    )


@dataclass
class Daylight:
    direction: torch.Tensor
    visible: bool
    skin: torch.Tensor
    reflection: torch.Tensor | None

    @classmethod
    def from_hdr(
        cls, image, profile, device, *, shade=False, reflect=False, frozen=False
    ):
        y = light.luminance(image, device)
        rays, weight = light.directions_for(profile, *y.shape, device)
        # Find the dominant direct source before G10 clamps the brightest samples.
        row, col = divmod(int(y.argmax()), y.shape[1])
        direction = rays[row, col]
        if direction[1] <= 0 or y[row, col] < 50 * y.median():
            raise ValueError("No distinct above-horizon sun in the lighting panorama")
        capped = y.clamp(0, 50 * float(y.median()))
        if shade:
            # Occlude the direct source and its immediate glare. Preserve the rest of the sky.
            disk = (rays @ direction) > math.cos(math.radians(1.5))
            capped = capped.masked_fill(disk, 0)
        skin = light.project(capped, rays, weight)
        reflection = None
        if reflect:
            reflection = ground_sh(image, rays, weight, y)
        # Match the original control's five-decimal Python literals exactly.
        if frozen:
            direction = direction.new_tensor([round(v, 5) for v in direction.tolist()])
        else:
            direction = direction.mul(1e5).round() / 1e5
        return cls(direction, not shade, skin, reflection)

    def shade(self, body, dark, normals, env, edge, spill, profile, *, shared=None):
        def bgr(b, g, r):
            return body.new_tensor([b, g, r])[None, :, None, None]

        direct = (normals * self.direction[None, :, None, None]).sum(1, keepdim=True)
        sun = blur(direct.clamp(0, 1), 6) * profile.key * self.visible
        if shared is not None:
            # Trade part of the existing key for the shared broad field.
            sun = sun * 0.72
        up = blur(normals[:, 1:2].clamp(0, 1), 10)
        gain = ((0.78 - luma(body)) / 0.65).clamp(0, 1)
        body = (
            body
            * bgr(0.94, 1.0, 1.02)
            * (1 + gain * (up * bgr(0.31, 0.24, 0.18) + sun * bgr(0.97, 1.13, 1.18)))
        )
        body = body + dark * (
            bgr(0.0035, 0.0032, 0.0029) + sun * bgr(0.019, 0.023, 0.024)
        )
        if shared is not None:
            body = body * torch.exp2(shared * gain)
        return body + profile.bounce * (
            env * (0.017 * edge + 0.014 * spill * (0.18 + sun))
            + sun * spill * bgr(0.010, 0.012, 0.013)
        )

    def reflect(self, body, fg, normals, alpha, masks):
        # Dark neutral knit and hair proxy for the Trees wardrobe. Suppress skin,
        # bright accessories, saturated print and translucent edge pixels.
        intensity = fg.mean(1, keepdim=True)
        dark = ((0.38 - intensity) / 0.16).clamp(0, 1)
        chroma = fg.amax(1, keepdim=True) - fg.amin(1, keepdim=True)
        neutral = ((0.20 - chroma) / 0.10).clamp(0, 1)
        usable = dark * neutral * masks.fabric
        mask = (
            blur(usable, 4)
            * usable
            * ((alpha - 0.90) / 0.1).clamp(0, 1)
            * (1 - masks.feather)
        )
        n = F.normalize(blur(normals * alpha, 12), dim=1)
        irradiance = (light.basis(n[0].permute(1, 2, 0)) @ self.reflection).permute(
            2, 0, 1
        )[None]
        # Modulate existing texture. Bound the extra irradiance on black fabric.
        gain = irradiance.clamp(0, 2) * 0.28
        return body * (1 + mask * gain)


def ground_sh(image, rays, weight, y):
    """BGR diffuse SH of the lower hemisphere, normalized by front-facing luma."""
    pixels = torch.as_tensor(image, device=rays.device)
    lower = (rays[..., 1] < 0).float() * weight
    cap = 50 * float(y.median())
    sh = torch.stack(
        [
            light.project(channel.clamp(0, cap), rays, lower)
            for channel in pixels.unbind(-1)
        ],
        1,
    )
    front = light.basis(rays.new_tensor([0.0, 0.0, 1.0])) @ sh
    mean = front @ rays.new_tensor([0.0722, 0.7152, 0.2126])
    if not torch.isfinite(mean) or mean <= 1e-6:
        raise ValueError("No usable ground illumination")
    return sh / mean


class Restaurant(Daylight):
    """Multi-source indoor approximation, preserving the matched restaurant grade."""

    @classmethod
    def from_panorama(cls, image, profile, device):
        y = light.luminance(image, device)
        rays, w = light.directions_for(profile, *y.shape, device)
        energy = y * w
        moment = (rays * energy[..., None]).sum((0, 1)) / energy.sum()
        if not torch.isfinite(moment).all() or moment.norm() < 0.05:
            raise ValueError("No stable indoor direction")
        skin = light.project(y.clamp(0, 50 * float(y.median())), rays, w)
        return cls(moment / moment.norm(), True, skin, None)

    def shade(self, body, dark, normals, env, edge, spill, profile, *, shared=None):
        return shade_room(body, dark, normals, env, edge, spill, profile, shared=shared)
