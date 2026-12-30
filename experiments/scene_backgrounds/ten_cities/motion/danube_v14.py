"""Two local repairs to Budapest V13Mix, leaving its plate inputs intact."""

import numpy as np
from integration import move
from scene_render.finish import camera
from seine_finish import gaussian, smooth
from treatment import START

from cities import blur, ramp
from danube_v13 import BudapestV13
from korzo_camera import PLACEMENTS, promenade, sample
from korzo_v9 import source_layers
from korzo_v9b import ironwork
from korzo_v10 import exposed_track


def collar_correction(optics):
    # In Korzo.png the shaft starts at x=1505 below the collar. The
    # symmetric solid core extends into the pale baked river by up to 3 px.
    # Reconsider only the outer lip in source coordinates, before defocus.
    rgb, alpha, y, x, post = source_layers()
    upright = ironwork(y, x, post)
    raw = np.dstack((rgb * alpha[..., None], alpha))
    window = np.s_[619:647, 1505:1514]
    level = rgb[window] @ np.float32([0.21, 0.72, 0.07])
    reject = ramp(level, 53, 102) * upright[window]
    removed = np.zeros_like(raw)
    removed[window] = raw[window] * reject[..., None]

    # Subtract the premultiplied leak and reveal the rear plane with the
    # same change in coverage. The gaps in that plane reveal live water.
    near = PLACEMENTS[optics.close].maps(x, y)[0]
    lost = blur(sample(removed, near), optics.iron)
    rear = exposed_track(raw, upright)
    back = promenade(optics, raw, np.zeros_like(raw), rear, x, y)
    return back * lost[..., 3:] - lost


class BudapestV14(BudapestV13):
    def __init__(self):
        super().__init__("V13Mix")
        self.fg += collar_correction(self.optics)


class GrainMatch:
    """Retune the single seeded sensor field after the shared camera move."""

    def expose_frame(self, composite, index):
        frame = super().expose_frame(composite, index)
        level = (camera(frame) * self.weights).sum(0, keepdim=True) * 255
        # Retain highlight roll-off. Compensate for the quiet synthesized
        # midtones and shadows, without boosting the recorded knit or skin.
        self.extra_gain = 0.08 + 0.43 * (1 - smooth(level, 54, 182))
        self.elapsed = (index - START) / 25
        return frame

    def finish_noise(self, noise, layer_alpha, x, y):
        common = super().finish_noise(noise, layer_alpha, x, y)
        coverage = noise.new_zeros((1, *noise.shape[-2:]))
        h, w = layer_alpha.shape[-2:]
        coverage[:, y : y + h, x : x + w] = layer_alpha
        presenter = gaussian(move(coverage, self.elapsed).clamp_max(1), 3)
        return common * (1 + self.extra_gain * (1 - presenter))
