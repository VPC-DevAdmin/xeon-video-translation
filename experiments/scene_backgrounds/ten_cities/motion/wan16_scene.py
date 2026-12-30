"""Budapest 16. Change the environment and material response around 15Mix."""

import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from scene_render.finish import camera
from seine_finish import gaussian, smooth
from treatment import COUNT, digest

from wan14_presenter import sub

PARENT16 = "NearTram-B-wan15Mix"
STUDIES = {
    "A": "hillside balance",
    "B": "cool sky on hair and wool",
    "C": "local optical wrap",
    "Mix": "hillside, sky and optical wrap",
}


def parent16(key, previous):
    assert key in STUDIES
    root = Path("../cities-motion-" + PARENT16)
    parent = json.loads((root / "Budapest.scene.json").read_text())
    assert parent["treatment"]["name"] == PARENT16
    assert parent["treatment"]["baseline"] == previous["treatment"]["name"]
    for k in (
        "analysis",
        "profile",
        "plate_sha256",
        "depth_sha256",
        "start",
        "plate_start",
        "detail",
        "restoration",
    ):
        assert parent[k] == previous[k], k
    for name, sha in parent["source_assets"].items():
        assert digest(root / name) == sha, name
        if name not in ("motion_near.py", "trial.txt", "wan14_presenter.py"):
            assert digest(name) == sha, name
    return parent


def ramp(v, lo, hi):
    t = np.clip((v - lo) / (hi - lo), 0, 1)
    return t * t * (3 - 2 * t)


class Hillside:
    """Wide, fixed bank grade in RGB plate space, before overhead wire and tram."""

    def __init__(self):
        y, x = np.ogrid[:490, :1590]
        self.field = (
            ramp(x, 190, 680)
            * (1 - ramp(x, 1140, 1590))
            * ramp(y, 15, 95)
            * (1 - ramp(y, 335, 490))
        ).astype("f")
        self.gain = np.array([0.963, 0.879, 0.815], "f")

    def __call__(self, plate):
        result = plate.copy()
        src = plate[:490, :1590].astype("f")
        # Keep the sky, tungsten lamps and floodlit stone out of the correction.
        low = cv.GaussianBlur(cv.cvtColor(src, cv.COLOR_RGB2GRAY), (0, 0), 4)
        w = (
            self.field
            * (1 - ramp(low, 108, 155))
            * (1 - ramp(src[:, :, 0] - src[:, :, 2], 3, 40))
        )
        w *= 1 - ramp(src.max(axis=2), 135, 190)
        result[:490, :1590] = np.rint(
            src * (1 + w[..., None] * (self.gain - 1))
        ).astype("uint8")
        return result


class Surround16:
    def configure_room(self):
        super().configure_room()
        self.response = []

    def optical_wrap(self, fg, a, bg, local, original):
        if self.study16 not in ("C", "Mix"):
            return fg + original * (local - fg).clamp_min(0)
        # One scattering kernel. Read only exterior samples, including the tram.
        external = 1 - a
        outer = gaussian(external, 9, 2)
        colour = gaussian(sub(bg, self.p.x) * external, 9, 2) / outer.clamp_min(0.055)
        # Luminance bounds keep lamp cores from drawing white lines on wool.
        delta = (0.72 * colour + 0.28 * local - fg).clamp_min(0)
        peak = delta.amax(0, keepdim=True)
        scatter = delta / (1 + peak * 3.8)
        edge = gaussian(external, 3.6) * 2
        mix = (
            (0.18 + 0.105 * smooth(peak, 0.012, 0.16))
            * edge.clamp(0, 1)
            * smooth(outer, 0.09, 0.24)
        )
        return fg + mix * scatter

    def light(self, rgb, a, bg, normals, spill, original, s):
        fg = super().light(rgb, a, bg, normals, spill, original, s)
        if self.study16 not in ("B", "Mix"):
            return fg
        # Let reflected skylight change chroma more than exposure. Exclude
        # facial skin, collar and lanyard. Use broad sky-facing material masks.
        y = self.yy
        soft = gaussian(a, 24, 4)
        up = (soft - sub(soft, 0, -54)).clamp(0, 1)
        lateral = (soft - 0.5 * (sub(soft, 45) + sub(soft, -45))).clamp(0, 1)
        hair = (1 - smooth(y, 152, 221)) * s.hair
        shoulder = (
            s.shoulder
            * smooth((self.xx - 924).abs(), 116, 185)
            * (1 - smooth(y, 526, 665))
        )
        shade = 1 - smooth(
            gaussian((camera(fg) * self.weights).sum(0, keepdim=True), 6, 2), 0.19, 0.39
        )
        material = (hair + shoulder).clamp(0, 1) * shade
        exposure = material * (0.46 + 1.10 * up + 0.56 * lateral).clamp(0, 1)
        gain = self.history.stabilize("sky16", exposure, 0.55, 0.065) * smooth(
            a, 0.48, 0.94
        )
        gain *= (1 - smooth(s.skin, 0.01, 0.17)) * ((hair + shoulder) > 0)
        gain *= 1 - 0.24 * (self.shade if self.active else 0)
        tint = fg.new_tensor([-0.0019, 0.0023, 0.011])[:, None, None]
        self.response.append(gain.amax())
        return (fg + gain * tint).clamp(0, 1)

    def report(self):
        super().report()
        if self.study16 in ("B", "Mix"):
            assert (
                len(self.response) == COUNT
                and torch.stack(self.response).amin().item() > 0
            )
