"""Indoor and daylight compositing. Tensors are NCHW BGR, with linear-light mixing."""

import math
from dataclasses import dataclass

import torch

from . import refine
from .geometry import blur


@dataclass(frozen=True)
class Indoor:
    yaw: float = -111
    pitch: float = -3
    hfov: float = 68
    vfov: float = 41.6
    exposure: float = 0.87
    balance: tuple = (0.58, 0.84, 1.5)  # RGB, for HDR projection
    defocus: float = 2.55
    edge_sigma: float = 1.08
    grain: float = 0.0085
    bounce: float = 1.0
    key: float = 1.0

    def __post_init__(self):
        if len(self.balance) != 3 or not all(
            math.isfinite(v) and v > 0 for v in (*self.balance, self.exposure)
        ):
            raise ValueError("Expected positive RGB balance and exposure")
        for name, lo, hi in [
            ("yaw", -180, 180),
            ("pitch", -90, 90),
            ("hfov", 1, 179),
            ("vfov", 1, 179),
            ("defocus", 0, 30),
            ("edge_sigma", 0, 5),
            ("grain", 0, 0.1),
            ("bounce", 0, 2),
            ("key", 0, 2),
        ]:
            if not lo <= getattr(self, name) <= hi:
                raise ValueError(f"{name} must be between {lo} and {hi}")


def linear(frame):
    return frame.clamp(0, 1) ** 2.2


def luma(x):
    return (x * x.new_tensor([0.0722, 0.7152, 0.2126])[None, :, None, None]).sum(
        1, keepdim=True
    )


def matte(prev, a, nxt):
    still = (prev - nxt).abs() < 0.25
    a = torch.where(still, 0.25 * prev + 0.5 * a + 0.25 * nxt, a)
    return ((blur(a, 1) - 0.12) / 0.80).clamp(0, 1)


def shade_room(body, dark, normals, env, edge, spill, profile, *, shared=None):
    def bgr(b, g, r):
        return body.new_tensor([b, g, r])[None, :, None, None]

    # Preserve the matched indoor material model for both variants.
    key = (
        blur((normals[:, 1:2] * 0.82 - normals[:, :1] * 0.43).clamp(0, 1), 8)
        * profile.key
    )
    gain = ((0.78 - luma(body)) / 0.65).clamp(0, 1)
    if shared is not None:
        key = key * 0.72
    body = body * bgr(0.78, 1.0, 1.17) * (1 + key * bgr(0.035, 0.17, 0.34))
    body = body + dark * (0.0025 + key * bgr(0.004, 0.008, 0.014))
    if shared is not None:
        body = body * torch.exp2(shared * gain)
    return body + profile.bounce * (
        env * (0.030 * edge + 0.028 * spill * (0.25 + key))
        + spill * key * bgr(0.002, 0.005, 0.010)
    )


def material(
    fg, a, normals, env, profile, daylight=None, *, cleanup=False, shared=None
):
    """Clean contaminated edges before adding restrained warm overhead and room light."""

    solid = (a > 0.97).float()
    support = blur(solid, 6)
    spread = blur(fg * solid, 6) / support.clamp_min(0.001)
    weight = ((0.97 - a) / 0.5).clamp(0, 1) * (support > 0.02)
    clean = torch.lerp(fg, spread, weight)
    near = (
        ((1 - blur((a > 0.5).float(), 22)) / 0.5).clamp(0, 1)
        * (a > 0.02)
        * (spread[:, :1] < spread[:, 1:].mean(1, keepdim=True) * 1.08)
    )
    cap = clean[:, 1:].mean(1, keepdim=True) * 1.03
    blue = clean[:, :1]
    clean = torch.cat(
        [torch.lerp(blue, torch.minimum(blue, cap), near), clean[:, 1:]], 1
    )
    spill = (blur(1 - a, 17) * 2).clamp(0, 1)
    edge = (blur(1 - a, 5) * 2).clamp(0, 1)
    body = linear(clean)
    dark = ((0.135 - luma(body)) / 0.105).clamp(0, 1)
    blue = body[:, :1]
    excess = (blue - 1.1 * body[:, 1:2]).clamp_min(0)
    body = torch.cat([blue - excess * dark * (0.35 + 0.52 * spill), body[:, 1:]], 1)
    if daylight is not None:
        if cleanup:
            body = refine.clean_fabric(body, dark, normals)
        body = daylight.shade(
            body, dark, normals, env, edge, spill, profile, shared=shared
        )
        return torch.lerp(body, blur(body, 1.1), 0.07 * spill)
    body = shade_room(body, dark, normals, env, edge, spill, profile)
    return torch.lerp(body, blur(body, 1.1), 0.07 * spill)


def composite(
    fg,
    alpha,
    plate,
    env,
    normals,
    masks,
    reference,
    profile,
    rng,
    daylight=None,
    *,
    cleanup=False,
    raw_alpha=None,
    finish=None,
    shared=None,
):
    body = material(
        fg, alpha, normals, env, profile, daylight, cleanup=cleanup, shared=shared
    )
    if daylight is not None and daylight.reflection is not None:
        body = daylight.reflect(body, fg, normals, alpha, masks)
    if finish is not None:
        body = finish.rim(body, alpha, normals, masks.fabric)
    feather = masks.feather
    layer = torch.lerp(body, reference, feather)
    outer = blur(alpha, profile.edge_sigma) if profile.edge_sigma else alpha
    a = torch.lerp(outer, alpha, feather)
    if raw_alpha is not None:
        layer, a = refine.transition(fg, layer, raw_alpha, alpha, a, masks.face)
    image = (layer * a + plate * (1 - a)).clamp(0, 1) ** (1 / 2.2)
    if profile.grain:

        def noise(shape):
            return torch.randn(shape, device=fg.device, generator=rng)

        grain = noise(alpha.shape) + 0.4 * noise(fg.shape)
        image = image + grain * profile.grain * (
            1 - (image.mean(1, keepdim=True) - 0.5).abs()
        ) * (1 - feather)
    return (image[0].permute(1, 2, 0).clamp(0, 1) * 255).round().byte()
