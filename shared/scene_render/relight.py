"""Optional refinements for the locked, waist-up E5 shot, in linear light."""

import torch
import torch.nn.functional as F

from .optics import expand, inside, smooth


def ramp(x, start, width):
    t = ((x - start) / width).clamp(0, 1)
    return t * t * (3 - 2 * t)


def luma(rgb, weights):
    return (rgb * weights).sum(0, keepdim=True)


class Surfaces:
    """Soft source cues keep lighting independent of speech tiles and the composite.

    Row ranges are proportions of the original camera frame. This calibration
    assumes a fixed camera and presenter crop, and is disabled by default.
    """

    def __init__(self, original, alpha, weights, rows):
        self.rows = rows
        self.weights = weights
        self.alpha = alpha
        # Normalize by coverage so the blue stage cannot tint edge samples.
        pooled = smooth(F.avg_pool2d(torch.cat((original * alpha, alpha)), 4, 4), 3)
        low = pooled[:3] / pooled[3:].clamp_min(0.01)
        r, g, b = low.split(1)
        y = luma(low, weights)
        warm = (
            ramp(r - g, -0.006, 0.05)
            * ramp(r - b, -0.018, 0.065)
            * ramp(r, 0.032, 0.125)
        )
        dark = 1 - ramp(y, 0.04, 0.06)
        navy = dark * ramp(b - r, 0.001, 0.012) * ramp(y, 0.003, 0.01)
        blue = (
            ramp(b - g, 0.008, 0.036)
            * ramp(b - 1.43 * g, 0.002, 0.022)
            * (1 - ramp(y, 0.08, 0.08))
        )
        self.y, self.skin, self.dark, navy, self.blue = expand(
            torch.cat((y, warm, dark, navy, blue)), alpha.shape[1:]
        ).split(1)
        self.hair = self.dark * (1 - ramp(rows, 0.18, 0.045))
        self.forehead = (
            self.skin * (1 - ramp(rows, 0.175, 0.063)) * ramp(self.y, 0.17, 0.21)
        )
        self.cloth = navy * ramp(rows, 0.37, 0.07)
        self.shoulder = self.cloth * (1 - ramp(rows, 0.49, 0.16))

    def daylight(self, nx, ny, sky, wall, amount):
        # Positive y is up in the DAViD field. The open sky is camera left.
        facing = (0.94 * ny - 0.68 * nx).clamp(0, 1)
        illumination = (luma(sky, self.weights) / 0.46).clamp(0.55, 1.1)
        tint = (wall / wall.mean().clamp_min(0.01) - 1).clamp(-0.32, 0.32)
        sky_ev = (0.40 * self.hair + 0.28 * self.shoulder) * facing * illumination
        fill = 0.14 * self.skin * (-nx).clamp(0, 1)
        bounce = 0.19 * tint * nx.clamp(0, 1) * (self.skin + self.cloth)
        # Remove a small part of the violet response at the shaded temple/jaw.
        shade = (
            (1 - ramp(self.y, 0.11, 0.18))
            * self.skin
            * (1 - ramp(self.rows, 0.35, 0.06))
        )
        neutral = (
            shade
            * nx.neg().clamp(0, 1)
            * sky.new_tensor([0.02, 0.11, -0.16])[:, None, None]
        )
        ev = sky_ev + fill + bounce + neutral - 0.125 * self.forehead
        return torch.exp2(amount * ev.clamp(-0.2, 0.35))

    def shadows(self, rgb, nx, ny, amount):
        # A wide fold signal and a separate fine band keep the chest midpoint steady.
        y = luma(rgb, self.weights)
        low = smooth(F.avg_pool2d(y, 6, 6), 7)
        coarse = expand(low, self.alpha.shape[1:])
        fine = smooth(y, 3)
        valley = ramp((coarse - fine) / (coarse + 0.012), 0.04, 0.39)
        sky = (0.88 * ny - 0.62 * nx).clamp(0, 1)
        weave = ((y - fine) / (fine + 0.009)).clamp(-0.52, 0.52)
        safe = inside(self.alpha, 4) * (1 - ramp(F.max_pool2d(y, 7, 1, 3), 0.07, 0.09))
        knit = self.cloth * (0.06 + 0.20 * sky) * weave
        hair = self.hair * 0.17 * weave
        collar = (
            self.dark * ramp(self.rows, 0.36, 0.06) * (1 - ramp(self.rows, 0.45, 0.08))
        )
        folds = torch.maximum(0.16 * self.cloth, 0.18 * collar) * valley
        scale = torch.exp2(-amount * safe * folds) * (1 + amount * safe * (knit + hair))
        # Localize blue reflections on the mic and watch with dark chroma
        # and proximity to the centerline or a wrist. Exclude cyan straps.
        h, w = self.alpha.shape[1:]
        x = (torch.arange(w, device=y.device)[None, None, :] - w * 0.5) / h
        mic = (
            (1 - ramp(abs(x), 0.05, 0.08))
            * ramp(self.rows, 0.40, 0.04)
            * (1 - ramp(self.rows, 0.50, 0.055))
        )
        # The mic's blue reflection extends above the deep collar shadows.
        # Gate at pixel scale to avoid desaturating the lettering or lanyard.
        r, g, b = rgb.split(1)
        reflection = (
            ramp(b - g, 0.018, 0.042)
            * ramp(b - r, 0.024, 0.052)
            * (1 - ramp(y, 0.105, 0.065))
        )
        mic *= reflection
        wrist = ramp(abs(x), 0.105, 0.08) * ramp(self.rows, 0.61, 0.12)
        hardware = (mic + wrist * self.blue).clamp_max(1) * inside(self.alpha, 3)
        return torch.lerp(rgb, y, 0.68 * amount * hardware) * scale

    def recover(self, source, delta, strength):
        # Protect the full face including eyes, lips and teeth, even if a
        # skin-color cue is weak. The correction precedes localized edits.
        face = (1 - ramp(self.rows, 0.36, 0.065)) * (1 - self.hair)
        keep = inside(self.alpha, 5) * (1 - 0.85 * torch.maximum(face, self.skin))
        # V15 already boosts the weave. A changing subpixel phase must not
        # translate into a second strong, flickering gain on these dark fibers.
        keep *= 1 - 0.87 * self.cloth - 0.35 * self.hair
        return (source + strength * keep * delta).clamp(0, 1)

    def calibration(self, rgb, amount):
        # Fixed shot calibration, no per-frame histogram or skin recoloring.
        y = luma(rgb, self.weights)
        highlight = self.forehead * ramp(y, 0.19, 0.24)
        shadow = (self.hair + self.dark * ramp(self.rows, 0.37, 0.06)) * ramp(
            rgb[2:] - rgb[:1], 0.01, 0.055
        )
        neutral = torch.lerp(rgb, y, 0.26 * amount * shadow)
        # Expand cloth separation around the measured mid-navy value.
        ev = self.cloth * ((y - 0.027) / 0.027).clamp(-1, 1) * 0.095 - 0.125 * highlight
        return neutral * torch.exp2(amount * ev)


def edge_response(fg, alpha, weights, rows, strength):
    """Enhance supported contours without growing the matte or sampling the stage."""
    y = luma(fg, weights)
    support = smooth(alpha, 3)
    base = smooth(y * alpha, 3) / support.clamp_min(0.01)
    interior = inside(alpha, 3)
    contour = (1 - interior) * ramp(alpha, 0.25, 0.65)
    hair = 1 - ramp(rows, 0.19, 0.075)
    # Strong material transitions get a smaller boost than hair at the boundary.
    gradient = abs(base - y) / (base + 0.016)
    gain = contour * (0.16 + 0.26 * hair) + 0.16 * interior * ramp(
        gradient, 0.075, 0.25
    )
    peak = F.max_pool2d(y.masked_fill(alpha < 0.25, 0), 3, 1, 1)
    floor = -F.max_pool2d(-y.masked_fill(alpha < 0.25, 2), 3, 1, 1)
    change = ((y - base) * gain).clamp(-0.022, 0.022)
    change = torch.minimum(change, (peak - y).clamp_min(0))
    change = torch.maximum(change, (floor - y).clamp_max(0))
    return fg * (1 + strength * (change / y.clamp_min(0.01)).clamp(-0.16, 0.16))


def lens(bg, depth, rows, strength):
    # Defocus the nearby facade. Protect the ground and distant bridge.
    facade = (1 - ramp(rows, 0.50, 0.22)) * (1 - depth)
    return torch.lerp(bg, smooth(bg, 3), 0.31 * strength * facade)
