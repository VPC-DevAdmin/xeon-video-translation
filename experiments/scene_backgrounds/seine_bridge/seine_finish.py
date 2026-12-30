"""Optional Seine presenter trials for the full-size English camera."""

import math

import torch
import torch.nn.functional as F
from scene_render.finish import camera, linear


def smooth(x, lo, hi):
    t = ((x - lo) / (hi - lo)).clamp(0, 1)
    return t * t * (3 - 2 * t)


def gaussian(a, sigma, step=1):
    """Separable Gaussian. Large fields are sampled on a coarse grid."""
    h, w = a.shape[-2:]
    v = a[:, None]
    if step > 1:
        v = F.avg_pool2d(v, step, step)
    s = sigma / step
    k = math.ceil(3 * s)
    g = torch.arange(-k, k + 1, dtype=a.dtype, device=a.device)
    g = torch.softmax(-0.5 * (g / s) ** 2, 0)
    v = F.conv2d(F.pad(v, (k, k, 0, 0), mode="replicate"), g.view(1, 1, 1, -1))
    v = F.conv2d(F.pad(v, (0, 0, k, k), mode="replicate"), g.view(1, 1, -1, 1))
    if step > 1:
        v = F.interpolate(v, (h, w), mode="bilinear", align_corners=False)
    return v[:, 0]


def soft_matte(a):
    # The source matte is native 1080p. Supersample the erosion only.
    # Round disk of radius 2 on the doubled grid. Replicate at the bottom crop.
    hi = F.interpolate(a[None], scale_factor=2, mode="bilinear", align_corners=False)
    d = -hi
    m = F.max_pool2d(d, 3, 1, 1)
    m = torch.maximum(m, F.max_pool2d(d, (5, 1), 1, (2, 0)))
    m = torch.maximum(m, F.max_pool2d(d, (1, 5), 1, (0, 2)))
    return gaussian(-F.avg_pool2d(m, 2)[0], 0.8).clamp(0, 1)


def tinted_black(signal):
    level = signal.new_tensor([11, 13, 17])[:, None, None]
    return signal + level / 255 * (1 - signal * 255 / 128).clamp(0, 1)


def edge_width(a):
    # Total horizontal partial coverage of each upper sleeve edge, in pixels.
    band = a[0, 590:685]
    return torch.stack(
        [
            ((side > 0.1) & (side < 0.9)).float().sum(-1).mean()
            for side in (band[:, 385:750], band[:, 1140:1495])
        ]
    )


class ReviewFinish:
    flare = False

    def wrap_strength(self):
        return 0.30

    def refine_alpha(self, source, alpha):
        a = super().refine_alpha(source, alpha)
        updated = soft_matte(a)
        if not hasattr(self, "widths"):
            self.widths = []
        self.widths.append(torch.stack([edge_width(a), edge_width(updated)]))
        return updated

    def light(self, rgb, alpha, bg, normals, spill, original, surfaces):
        fg = super().light(rgb, alpha, bg, normals, spill, original, surfaces)
        out = camera(fg * (2 ** (-1 / 3)))
        if self.flare:
            out = out + (1 - out) * 0.05 * gaussian(camera(bg), 150, 20)
        else:
            out = tinted_black(out)
        local = gaussian(camera(bg), 20, 4)
        # Gate the screen effect away from dark stone. The common compositor
        # premultiplies by coverage, so use the interior band only once here.
        water = smooth((local * self.weights).sum(0, keepdim=True), 0.31, 0.62)
        wrap = gaussian(1 - alpha, 2.5) * water
        out = out + (1 - out) * local * self.wrap_strength() * wrap
        cloth = surfaces.cloth * (1 - surfaces.skin) * smooth(self.rows, 0.41, 0.49)
        out = torch.lerp(out, gaussian(out, 0.65), cloth)
        # Treat light, near-neutral fabrics only. Protect his skin, badge
        # print and cyan lanyard from the optional cooler white point.
        spread = out.amax(0, keepdim=True) - out.amin(0, keepdim=True)
        neutral = smooth(out.mean(0, keepdim=True), 0.39, 0.60) * (
            1 - smooth(spread, 0.09, 0.2)
        )
        neutral *= smooth(self.rows, 0.35, 0.43) * (1 - surfaces.skin)
        out = out * (1 + neutral * out.new_tensor([-0.04, 0, 0.04])[:, None, None])
        return linear(out.clamp(0, 1))

    def expose_frame(self, composite, index):
        frame = super().expose_frame(composite, index)
        y = (camera(frame) * self.weights).sum(0, keepdim=True) * 255
        self.grain_mod = (1 + 0.25 * (1 - smooth(y, 25, 50))) * (
            1 - smooth(y, 205, 230)
        )
        return frame

    def finish_noise(self, *args):
        return super().finish_noise(*args) * self.grain_mod


class FlareFinish(ReviewFinish):
    flare = True


class SkinFinish(FlareFinish):
    """E Flare plus a bounded achromatic source residual before sensor grain."""

    def configure_room(self):
        import numpy as np
        from treatment import COUNT

        super().configure_room()
        band = np.load("skin.npy", allow_pickle=False)
        assert band.shape == (COUNT, 202, 237) and np.isfinite(band).all()
        assert abs(band).max() <= 5
        self.skin_band = torch.as_tensor(band, device=self.device)

    def light(self, rgb, alpha, bg, normals, spill, original, surfaces):
        from treatment import START, position

        fg = super().light(rgb, alpha, bg, normals, spill, original, surfaces)
        x, y = position(self)
        area = (slice(None), slice(y + 97, y + 299), slice(x + 88, x + 325))
        delta = self.skin_band[self.frame_id - START] * surfaces.skin[area]
        src = fg[area]
        changed = linear((camera(src) + delta / 255).clamp(0, 1))
        src.copy_(torch.where(delta != 0, changed, src))
        return fg
