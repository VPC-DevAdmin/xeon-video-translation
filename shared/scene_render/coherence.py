"""Motion-compensated history for masks and gain only. Never average RGB frames."""

import numpy as np
import torch
import torch.nn.functional as F

from .optics import inside, smooth


class History:
    def __init__(self):
        self.index = None
        self.grey = None
        self.saved = {}

    def begin(self, src, index, alpha):
        import cv2

        h, w = src.shape[:2]
        size = (max(w // 4, 48), max(h // 4, 48))
        grey = cv2.cvtColor(
            cv2.resize(src, size, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY
        )
        self.grid = None
        self.motion = 0.0
        if self.index is not None and self.index + 1 == index:
            flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)
            v = flow.calc(grey, self.grey, None)
            xy = np.indices(grey.shape, dtype=np.float32)[::-1].transpose(1, 2, 0) + v
            prev = cv2.remap(
                self.grey, xy, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
            )
            err = cv2.blur(cv2.absdiff(prev, grey).astype("f"), (3, 3))
            speed = np.linalg.norm(v, axis=-1)
            trust = np.clip((13 - err) / 10, 0, 1) * np.clip((3 - speed) / 2, 0, 1)
            if err.mean() < 18:
                # align_corners=False uses normalized pixel centers.
                low = np.dstack(
                    (
                        2 * v[:, :, 0] / size[0],
                        2 * v[:, :, 1] / size[1],
                        trust,
                        np.clip(speed / 1.6, 0, 1),
                    )
                )
                field = torch.as_tensor(
                    low, device=alpha.device, dtype=alpha.dtype
                ).permute(2, 0, 1)
                full = F.interpolate(
                    field[None], (h, w), mode="bilinear", align_corners=False
                )[0]
                if not hasattr(self, "uv"):
                    x = (torch.arange(w, device=alpha.device) + 0.5) * 2 / w - 1
                    y = (torch.arange(h, device=alpha.device) + 0.5) * 2 / h - 1
                    self.uv = torch.stack(torch.meshgrid(x, y, indexing="xy"), -1)
                self.grid = (self.uv + full[:2].permute(1, 2, 0))[None]
                self.trust = full[2:3]
                self.motion = full[3:]
        if self.grid is None:
            self.saved.clear()
        self.index = index
        self.grey = grey

    def stabilize(self, key, current, amount, limit):
        if key in self.saved:
            old = F.grid_sample(
                self.saved[key][None],
                self.grid,
                align_corners=False,
                padding_mode="border",
            )[0]
            current = (
                current + (old - current).clamp(-limit, limit) * self.trust * amount
            )
        self.saved[key] = current
        return current


def matte(history, source, alpha, rows, amount):
    # Refine only fractional coverage. Preserve the original silhouette and
    # retain fast hand blur by rejecting history on motion and disocclusions.
    y = source.mean(0, keepdim=True)
    mixed = 4 * alpha * (1 - alpha)
    hair = ((0.24 - rows) / 0.055).clamp(0, 1)
    dark = (smooth(y, 5) - y).clamp(-0.18, 0.18)
    target = alpha + amount * mixed * hair * 0.36 * dark
    stable = history.stabilize("alpha", target, 0.55 * amount, 0.085)
    return (target + mixed * (stable - target)).clamp(0, 1)


def edge_color(fg, alpha, amount):
    # Estimate uncontaminated foreground chroma locally. Preserve detail,
    # and never infer a new opaque pixel outside the source matte.
    core = alpha**5
    mass = smooth(core, 7)
    inner = smooth(fg * core, 7) / mass.clamp_min(0.01)
    confidence = (mass * 5).clamp_max(1) * (1 - inside(alpha, 2))
    excess = (fg[2:] - fg[1:2] * 1.15 - 0.004).clamp_min(0)
    blue = (
        fg[2:]
        - amount
        * confidence
        * torch.minimum(excess, (fg[2:] - inner[2:]).clamp_min(0))
        * 0.85
    )
    return torch.cat([fg[:2], blue])


def contact(layer, background, amount):
    # The plate is sampled after placement and focus, before compositing.
    a = layer[3:]
    rim = (1 - inside(a, 2)) * a
    reflected = smooth(F.avg_pool2d(background, 4, 4, ceil_mode=True), 3)
    reflected = F.interpolate(
        reflected[None], a.shape[1:], mode="bilinear", align_corners=False
    )[0]
    # Bound the response in premultiplied space to avoid a bright outline.
    lift = (reflected * a - layer[:3]).clamp(-0.018 * a, 0.018 * a)
    return layer[:3] + amount * 0.29 * rim * lift


def camera_response(rgb, weights, amount):
    y = (rgb * weights).sum(0, keepdim=True).clamp(0, 1)
    # One mild optical low-pass, with a shared highlight shoulder.
    scatter = smooth(rgb, 3) - rgb
    return (rgb + 0.061 * amount * scatter) * (
        1 - 0.048 * amount * ((y - 0.55) / 0.45).clamp_min(0) ** 2
    )


def sensor_noise(out, weights, grain, amount, generator):
    y = (out * weights).sum(0, keepdim=True) / 255

    # Shot plus read noise, with a small correlated chroma component.
    def noise(channels):
        return torch.randn(
            (channels, *y.shape[1:]), device=y.device, generator=generator
        )

    amplitude = (0.38 + 1.52 * torch.sqrt(y.clamp(0, 1))) * (1 - 0.54 * y**3)
    lum = noise(1)
    chroma = smooth(noise(3), 3)
    chroma = chroma - (chroma * weights).sum(0, keepdim=True)
    return 0.66 * grain * amplitude * (lum + 0.52 * amount * chroma)


def weave_contrast(history, rgba, cloth, weights, amount):
    """Stabilize the local RMS at the final sampling scale, preserving phase.

    Move only a low-bandwidth contrast estimate between grids. Never resample
    the presenter again, reuse an earlier thread pattern or alter coverage.
    """
    rgb, a = rgba[:3], rgba[3:]
    y = (rgb * weights).sum(0, keepdim=True)
    high = y - smooth(y, 3)
    size = y.shape[-2:]

    def resize(x, target):
        return F.interpolate(x[None], target, mode="bilinear", align_corners=False)[0]

    power = smooth(F.avg_pool2d(high.square(), 6, 6, ceil_mode=True), 5)
    rms = (power + 1e-7).sqrt()
    field = resize(rms, cloth.shape[1:])
    reference = history.stabilize("weave_rms", field, 0.82, 0.002)
    correction = ((reference - field) / field).clamp(-0.16, 0.16)
    keep = inside(a, 5) * (1 - ((F.max_pool2d(y, 9, 1, 4) - 0.065) / 0.05).clamp(0, 1))
    change = resize(correction * cloth, size) * high * keep * amount
    gain = (change / y.clamp_min(0.006)).clamp(-0.1, 0.1)
    return torch.cat((torch.minimum(rgb * (1 + gain), a), a))
