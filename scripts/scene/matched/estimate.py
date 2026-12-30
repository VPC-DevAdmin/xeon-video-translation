"""Estimate low-frequency illumination from a single outdoor display plate (#8)."""

from dataclasses import replace

import cv2
import torch
from torch.nn import functional as F

from . import daylight, light, response


def estimate(image, profile, device, rim):
    """Use broad linear BGR samples as proxies for the visible hemisphere.

    Keep an achromatic fill for unobserved directions. This is a lighting
    heuristic, not an inverse rendering of the sun or an HDR reconstruction.
    """
    if image is None or min(image.shape[:2]) < 8:
        raise ValueError("Missing or undersized lighting plate")
    small = cv2.resize(image, (96, 54), interpolation=cv2.INTER_AREA)
    samples = (torch.as_tensor(small, device=device).float() / 255) ** 2.2
    luma = samples.new_tensor([0.0722, 0.7152, 0.2126])
    # Sample beyond the presenter. The plate is clean, before compositing.
    zones = torch.stack(
        [
            area.mean((0, 1))
            for area in (
                samples[:14],
                samples[34:],
                samples[8:43, :31],
                samples[8:43, -31:],
            )
        ]
    )
    levels = zones @ luma
    if float(levels.mean()) < 1e-4:
        raise ValueError("Too dark to estimate scene light")
    colors = zones / levels.clamp_min(0.01)[:, None]
    colors = 1 + (colors - 1).clamp(-0.6, 0.6) * 0.76
    # Soft sky and reflected ground with lower energy from the sides.
    power = (levels / levels.mean()).clamp(0, 2.5) * levels.new_tensor(
        [1.2, 0.8, 0.85, 0.85]
    )
    axes = samples.new_tensor([[0, 1, 0], [0, -1, 0], [-1, 0, 0], [1, 0, 0]])
    rays, weight = light.directions_for(
        replace(profile, yaw=0, pitch=0), 64, 128, device
    )
    field = 0.25 + (rays @ axes.T).clamp_min(0).square() @ (power[:, None] * colors)
    sh = torch.stack(
        [light.project(channel, rays, weight) for channel in field.unbind(-1)], 1
    )
    # Horizontal asymmetry sets the broad key. Avoid an unstable sign flip
    # on uniformly lit plates. Camera-facing fill is unknown.
    y = samples[:36] @ luma
    axis = torch.linspace(-1, 1, y.shape[1], device=device)
    tilt = ((y * axis).mean() / y.mean().clamp_min(1e-4) * 4).clamp(-1, 1)
    direction = F.normalize(
        torch.stack([tilt, tilt.new_tensor(0.85), tilt.new_tensor(-0.24)]), dim=0
    )
    # Discard dark occluders (e.g. trees) when estimating the key strength.
    sky = y[:14]
    bright = sky[sky >= sky.mean() * 0.65]
    contrast = (2.6 * bright.std(unbiased=False) / bright.mean().clamp_min(1e-4)).clamp(
        0.12, 0.75
    )
    key = colors[0] * 0.5 + (colors[2] * (1 - tilt) + colors[3] * (1 + tilt)) * 0.25
    source = key / key.max()
    sun = daylight.Daylight(direction, True, sh @ luma, None)
    finish = response.Response(
        direction, source, sh, float(contrast) * 0.06 if rim else 0.0
    )
    # Ground and sky bounce on otherwise neutral hair and fabric.
    finish.bounce = (colors[:2] - 1).clamp(-0.38, 0.38) * 0.46
    return sun, finish, replace(profile, key=float(contrast))
