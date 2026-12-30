"""Tower Bridge lounge. Scene-specific light transport approximations in linear RGB."""

import math

import torch
import torch.nn.functional as F

# E through I share a plate and camera. Offsets are in output pixels.
F_OFFSET = (78, 82)
F_KERNEL = 5
F_SHADOW_EV = -1.6
PROJECTION_SCALE = 1.035
# Halve displacement at every point on F's silhouette, including the
# extra reach of the enlarged projection at the elbows and crown.
I_OFFSET = tuple(d // 2 for d in F_OFFSET)
I_SCALE = 1 + (PROJECTION_SCALE - 1) / 2
I_SHADOW_EV = F_SHADOW_EV / 2
M_SHADOW_GAIN = 1.25
G_OFFSET = (F_OFFSET[0], F_OFFSET[1] + 70)
G_KERNEL = (9, 9, 11)  # Approximately 100 px from 10% to 90% coverage.
G_OPACITY = 0.33


def shadow_transmission(coverage, ev, opacity=None, *, gain=1.0):
    """Scale the light blocked at every coverage, including the soft edge."""
    base = 1 - opacity * coverage if opacity is not None else torch.exp2(ev * coverage)
    if gain == 1.0:
        return base
    return (1 - gain * (1 - base)).clamp(0, 1)


def smooth(x, lo, hi):
    t = ((x - lo) / (hi - lo)).clamp(0, 1)
    return t * t * (3 - 2 * t)


def wall_shadow(
    alpha,
    profile,
    output_hw,
    *,
    offset=(-42, 36),
    kernel=9,
    projection_scale=PROJECTION_SCALE,
):
    """Project current coverage onto wood. Reduce contrast below the shoulders."""
    h, w = output_hw
    # Work at 1/8 resolution, then reconstruct before lens response.
    small = F.avg_pool2d(alpha[None], 8, 8)
    sy, sx = small.shape[-2:]
    x = torch.arange(w // 8, device=alpha.device, dtype=alpha.dtype) * 8 + 3.5
    y = torch.arange(h // 8, device=alpha.device, dtype=alpha.dtype) * 8 + 3.5
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    # Small projection expansion around chest height. Offset is calibrated
    # in output pixels, independent of the later camera transform.
    u = ((xx - offset[0] - 1330) / projection_scale + 1330 - profile.x + 0.5) / (
        8 * sx * profile.scale
    )
    v = ((yy - offset[1] - 510) / projection_scale + 510 - profile.y + 0.5) / (
        8 * sy * profile.scale
    )
    projected = F.grid_sample(
        small,
        torch.stack([2 * u - 1, 2 * v - 1], -1)[None],
        mode="bilinear",
        align_corners=False,
        padding_mode="border",
    )
    # Use odd widths so every box pass stays centered on the same point.
    widths = (kernel,) * 3 if isinstance(kernel, int) else kernel
    for width in widths:
        projected = F.avg_pool2d(
            projected, width, 1, width // 2, count_include_pad=False
        )
    fixture = smooth(xx, 1680, 1770)
    if offset[0] > 0:
        # Keep the sconce pool illuminated. Below the fixture the entire
        # wall can receive the arm shadow, without a vertical cutoff.
        fixture = fixture * (1 - smooth(yy, 440, 640))
    wood = smooth(xx, 881, 905) * (1 - fixture)
    falloff = 1 - 0.23 * smooth(yy, 580, 1030)
    return F.interpolate(
        projected * wood * falloff, size=(h, w), mode="bilinear", align_corners=False
    )[0]


def lamp_return(fg, alpha, x, y, gain=1.0):
    """Apply warm reflected light only where the right-hand lamp can reach."""
    # Sample coverage toward the light at several distances. The emitter
    # sits at the right and above the shoulder. Protect the center of the face.
    a = F.avg_pool2d(alpha[None], 4, 4)

    def open_side(dx, dy):
        padded = F.pad(a, (0, dx, dy, 0), mode="replicate")
        return 1 - padded[:, :, : a.shape[2], dx:]

    visible = 0.35 * open_side(4, 1) + 0.40 * open_side(10, 3) + 0.25 * open_side(18, 6)
    visible = F.avg_pool2d(visible, 5, 1, 2, count_include_pad=False)
    facing = F.interpolate(
        visible, alpha.shape[-2:], mode="bilinear", align_corners=False
    )[0]
    facing *= smooth(alpha, 0.2, 0.9)
    head = smooth(x, 245, 306) * (1 - smooth(y, 315, 391)) * smooth(y, 26, 95)
    cheek = smooth(x, 256, 309) * smooth(y, 218, 249) * (1 - smooth(y, 310, 344))
    shoulder = smooth(x, 345, 470) * smooth(y, 335, 434) * (1 - smooth(y, 552, 727))
    # Diffuse response plus a low warm sheen on very dark hair and wool.
    # The emitter contributes fill, it does not replace the main key.
    light = facing * (0.86 * head + 0.39 * cheek + 0.69 * shoulder)
    warm = fg.new_tensor([1.0, 0.57, 0.28])[:, None, None]
    return fg + gain * warm * light * (0.028 + 0.26 * fg) * (1 - fg.clamp(0, 1))


def camera(t):
    progress = max(0, min(t / 15, 1))
    push = 0.006 * progress * progress * (3 - 2 * progress)
    zoom = 1.005 + push
    dx = 1.62 * math.sin(0.55 * t) + 0.32 * math.sin(1.24 * t + 0.31)
    dy = 1.23 * math.sin(0.72 * t + 0.19) + 0.22 * math.sin(1.37 * t)
    return zoom, dx, dy


def move(frame, t):
    h, w = frame.shape[-2:]
    zoom, dx, dy = camera(t)
    theta = frame.new_tensor(
        [[1 / zoom, 0, -2 * dx / (w * zoom)], [0, 1 / zoom, -2 * dy / (h * zoom)]]
    )
    grid = F.affine_grid(theta[None], (1, 3, h, w), align_corners=False)
    return F.grid_sample(
        frame[None], grid, mode="bicubic", align_corners=False, padding_mode="border"
    )[0].clamp_min(0)


def mixed_light(fg, x, y, gain=1.0):
    """Warm diffuse whites and dark wool while retaining skin and saturated dyes."""
    r, g, b = fg.clamp_min(0).split(1)
    level = 0.21 * r + 0.72 * g + 0.07 * b
    # The lanyard and blue badge have a much larger channel spread than
    # the collar. Suppress the correction on saturated ink, skin and eyes.
    spread = (fg.amax(0, keepdim=True) - fg.amin(0, keepdim=True)) / (level + 0.03)
    neutral = (1 - smooth(spread, 0.40, 0.78)) * smooth(level, 0.058, 0.19)
    # The pale cyan portions of the strap can have moderate overall
    # saturation. Reject green-over-red excess as well as saturated blues.
    cyan = smooth((g - r) / (level + 0.03), 0.095, 0.245)
    neutral *= 1 - 0.96 * cyan
    below = smooth(y, 332, 416)
    white = neutral * below * (0.88 + 0.12 * smooth(x, 90, 308))
    # Broad off-axis sconce fill. Confine the strongest return to the
    # image-right sleeve, leaving the window side cool and preserving knit.
    wool = smooth(x, 312, 516) * below * (1 - smooth(y, 540, 929))
    wool = wool * (1 - smooth(level, 0.045, 0.145)) * (1 - smooth(r - b, 0.012, 0.08))
    tint = fg.new_tensor([0.325, 0.012, -0.292])[:, None, None]
    fill = fg.new_tensor([0.42, 0.12, -0.075])[:, None, None]
    out = fg * (1 + white * tint + gain * wool * fill)
    # Attenuate just the brightest part of the tracked forehead. A broad
    # spatial envelope avoids drawing texture or sharpening a specular spot.
    brow = 1 - smooth(((x - 205) / 94) ** 2 + ((y - 137) / 39) ** 2, 0.13, 1)
    return out * (1 - 0.067 * brow * smooth(level, 0.32, 0.52))
