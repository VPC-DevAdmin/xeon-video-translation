"""Optional source texture, diffuse material response and shared camera controls."""

import torch
import torch.nn.functional as F


def inside(alpha, radius):
    return -F.max_pool2d(-alpha, radius * 2 + 1, 1, radius)


def smooth(x, k):
    return F.avg_pool2d(x, k, 1, k // 2, count_include_pad=False)


def expand(x, shape):
    return F.interpolate(x[None], shape, mode="bilinear", align_corners=False)[0]


def local_contrast(rgb, alpha, weights, strength):
    """Keep fine texture away from seams, strong edges and matte transitions."""
    y = (rgb * weights).sum(0, keepdim=True)
    log = torch.log2(y + 0.024)
    fine = smooth(log, 3)
    mid = smooth(fine, 7)
    # Normalize the broad sample by alpha to exclude the booth.
    pool = smooth(F.avg_pool2d(torch.cat((log * alpha, alpha)), 5, 5), 7)
    base = expand(pool[:1] / pool[1:].clamp_min(0.01), alpha.shape[1:])
    edge = F.max_pool2d(log, 5, 1, 2) + F.max_pool2d(-log, 5, 1, 2)
    keep = ((2.5 - edge) / 1.8).clamp(0, 1) * inside(alpha, 6)
    r, g, b = rgb.split(1)
    skin = ((r - g) / 0.06).clamp(0, 1) * ((r - b) / 0.07).clamp(0, 1)
    # Reduce fine-band gain on skin and the already enhanced navy knit.
    amount = 0.44 - 0.32 * skin - 0.25 * ((0.09 - y) / 0.07).clamp(0, 1)
    ev = (
        amount.clamp_min(0.08) * (log - fine)
        + 0.15 * (fine - mid)
        + 0.085 * (mid - base)
    )
    return rgb * torch.exp2(strength * keep * ev.clamp(-0.19, 0.19))


def material_gain(original, alpha, weights, rows, nx, ny, sky, wall, strength):
    """Soft reflectance proxies derived before any localized speech edit."""

    def pool(x):
        return smooth(F.avg_pool2d(x, 4, 4), 3)

    low = pool(original * alpha) / pool(alpha).clamp_min(0.05)
    r, g, b = low.split(1)
    y = (low * weights).sum(0, keepdim=True)

    def ramp(x, start, span):
        return ((x - start) / span).clamp(0, 1)

    warm = ramp(r - g, 0.002, 0.038) * ramp(r - b, -0.012, 0.055) * ramp(r, 0.028, 0.07)
    dark = 1 - ramp(y, 0.034, 0.065)
    strap = ramp(b - r, 0.045, 0.15) * ramp(g - r, 0.03, 0.1) * ramp(g, 0.095, 0.19)
    glint = ramp(y, 0.46, 0.29) * (1 - warm)
    skin, dark, strap, glint = expand(
        torch.cat((warm, dark, strap, glint)), alpha.shape[1:]
    ).split(1)
    top = (1 - ramp(rows, 0.21, 0.115)) * dark
    upper = (0.56 * ny - 0.44 * nx).clamp(-1, 1)
    # A cool, diffuse upper-left sky and warmer, weaker facade return.
    reflected = torch.lerp(sky, wall, (0.48 + 0.42 * nx).clamp(0, 1))
    skin_return = original.new_tensor([0.025, 0.056, -0.042])[:, None, None]
    ev = skin * (0.044 + 0.13 * upper + skin_return + 0.21 * reflected)
    ev += dark * (0.26 * upper - 0.055 + 0.18 * reflected) + top * (0.18 + 0.23 * upper)
    ev += strap * (0.14 * upper - 0.075) + glint * (0.11 + 0.14 * upper)
    return torch.exp2(strength * ev.clamp(-0.34, 0.39))


def photographic(rgb, weights, strength):
    """Shared scene-referred curve with a gentle shoulder and deeper low mids."""
    y = (rgb * weights).sum(0, keepdim=True).clamp(0, 1)
    anchor = 0.175 * (y - 0.155) / (y + 0.155)
    shoulder = 0.11 * ((y - 0.49) / 0.51).clamp(0, 1).square()
    ev = anchor * (1 - y) - shoulder
    return rgb * torch.exp2(strength * ev)
