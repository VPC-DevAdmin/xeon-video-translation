"""Cumulative daylight experiments. Operate on lighting fields and matte coverage."""

import torch
from torch.nn import functional as F

from .geometry import blur


def source_fields(src, valid, ratio, ref, room, mean, gain):
    """Residual blue from the room and partial removal of fitted source shading."""
    # Use the uncontaminated side of the same person's skin distribution.
    # Exclude deep shadows, eyes, lips and eyebrows from the neighborhood fit.
    support = blur(valid, 12)
    rg = blur(src[:, 2:3] * valid, 12) / blur(src[:, 1:2] * valid, 12).clamp_min(1e-4)
    confidence = ((support - 0.06) / 0.38).clamp(0, 1)
    excess = (1 - ref / ratio.clamp_min(1e-4)).clamp(0, 0.68)
    target = 1 - excess
    # G10 already compensates some of this. Only remove the remaining excess.
    blue = torch.lerp(gain, torch.minimum(target, gain), 0.86 * confidence)
    # Suppress the magenta cast only where blue contamination is also supported.
    green = 1 + confidence * excess * ((rg - 1.28) * 0.16).clamp(0, 0.12)
    neutralize = ((mean - room) * 0.24).clamp(-0.14, 0.14)
    return blue, green, neutralize


def clean_fabric(body, dark, normals):
    """Reduce residual blue and the overhead studio highlight on dark, neutral cloth."""
    b, g, r = body.split(1, dim=1)
    # Saturated accessories and printed areas are outside the neutral knit estimate.
    neutral = (1 - (b - g).abs() / (g + 0.025)).clamp(0, 1)
    weight = dark * neutral
    excess = (b - 1.04 * g).clamp_min(0)
    clean = torch.cat((b - 0.72 * weight * excess, g, r), 1)
    overhead = blur(normals[:, 1:2].clamp(0, 1), 10)
    return clean * torch.exp2(-0.12 * weight * overhead)


def transition(fg, layer, raw, alpha, baseline, face):
    """Reconstruct only boundary colors and coverage, keeping opaque skin intact."""
    # The source has a blue wall. Estimate it locally from empty pixels.
    exterior = (raw < 0.015).float()
    interior = ((raw > 0.99) & (alpha > 0.98)).float()
    outside = blur(exterior, 4)
    inside = blur(interior, 3)
    wall = blur(fg * exterior, 4) / outside.clamp_min(0.001)
    pigment = blur(layer * interior, 3) / inside.clamp_min(0.001)
    # Solve the partial pixel in the decoded domain. Bound the estimate using
    # nearby interior color where alpha is too low or the wall is uncertain.
    recovered = ((fg - (1 - raw) * wall) / raw.clamp_min(0.2)).clamp(0, 1) ** 2.2
    trust = ((raw - 0.30) / 0.5).clamp(0, 1) * (outside / 0.25).clamp(0, 1)
    estimate = torch.lerp(
        pigment, torch.minimum(recovered, pigment * 1.55 + 0.008), trust * 0.5
    )
    support = (inside / 0.12).clamp(0, 1)
    boundary = ((1 - alpha) * 1.7).clamp(0, 1) * support
    layer = torch.lerp(layer, estimate, boundary)
    # Preserve fractional coverage in the current matte. Fast motion should
    # not inherit an old silhouette. Avoid a hard choke on semi-transparent hair.
    soft = blur(raw, 0.85)
    coverage = torch.lerp(baseline, soft, 0.66 * support)
    protected = (face > 0.99) & (alpha == 1)
    return layer, torch.where(protected, alpha, coverage)


def incident(normals, alpha, direction):
    """One low-frequency key shared across skin, hair and fabric."""
    n = F.normalize(blur(normals * alpha, 16), dim=1)
    cosine = (n * direction[None, :, None, None]).sum(1, keepdim=True)
    # A broad transition keeps the response smooth near grazing incidence.
    key = (cosine + 0.13).clamp(0, 1)
    return ((key - 0.32) * 0.68).clamp(-0.20, 0.32)


def selective_delight(src, valid, ref, blue, green, unlight, room, mean):
    """Suppress residual cool spill and soften strong fitted source shading (#7).

    Inspect the residual AFTER G10 cleanup on a smaller neighborhood. The shot
    reference comes from the same face. No external skin target or detail blur.
    """
    b, g, r = blur(src * valid, 4).split(1, dim=1)
    support = ((blur(valid, 4) - 0.10) / 0.55).clamp(0, 1)
    residual = b * blue / (g * green).clamp_min(1e-4)
    excess = (1 - 1.06 * ref / residual.clamp_min(1e-4)).clamp(0, 0.54)
    # Strong green/blue without red is more likely a colored accessory.
    confidence = support * ((r / g.clamp_min(1e-4) - 0.95) / 0.42).clamp(0, 1)
    spill = blur(confidence * excess, 2)
    blue = blue * (1 - 0.76 * spill)
    green = green * (1 + 0.17 * spill)
    # Neutralize the tails of the fitted studio lobe, not local image contrast.
    deviation = mean - room
    weight = ((deviation.abs() - 0.08) / 0.44).clamp(0, 1)
    extra = (deviation * 0.26).clamp(-0.14, 0.14)
    return blue, green, unlight + extra * weight
