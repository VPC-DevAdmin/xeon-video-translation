"""Soft occlusion of the E2 iron and cool sky fill, on the same cached plate."""

import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
import torch.nn.functional as F
from scene_render.finish import camera, linear
from seine_finish import gaussian, smooth
from treatment import COUNT, digest

from cities import blur
from film import render
from korzo_camera import PLACEMENTS, sample
from korzo_v9 import source_layers
from korzo_v9b import ironwork
from korzo_v10 import LENSES
from motion_v10 import E2Mix


def receiver():
    # Reuse the exact E2 projection and native defocus. Finials high
    # above the rail are outside the illuminated part of the projection.
    _, alpha, y, x, post = source_layers()
    bars = (abs(y - 597) <= 13) | (abs(y - 719) <= 11)
    coverage = alpha * np.maximum(ironwork(y, x, post), bars)
    near, _, _ = PLACEMENTS["E2"].maps(x, y)
    iron = blur(sample(coverage, near), LENSES["E2"].iron)
    return cv.resize(iron, (1920, 1080), interpolation=cv.INTER_CUBIC).clip(0, 1)


class Interaction(E2Mix):
    def configure_room(self):
        super().configure_room()
        assert self.p.scale == 1 and self.p.x == -10 and self.p.y == 0
        rail = torch.as_tensor(receiver(), device=self.device)[None]
        self.rail = smooth(rail, 0.18, 0.98) * smooth(self.rows, 0.45, 0.51)
        # An elevated soft frontal source slightly camera-left. Project
        # the live silhouette down and right over the near railing only.
        x, y = (
            torch.arange(1920, device=self.device)[None, None, :].float(),
            self.rows * 1079,
        )
        u = 940 + (x - 940 - 38) / 1.14 - self.p.x
        v = 510 + (y - 510 - 52) / 1.14
        u, v = torch.broadcast_tensors(u / 959.5 - 1, v / 539.5 - 1)
        self.grid = torch.stack([u, v], dim=-1)
        self.audit_light = []

    def light(self, rgb, alpha, bg, normals, spill, original, surfaces):
        fg = super().light(rgb, alpha, bg, normals, spill, original, surfaces)
        projected = F.grid_sample(
            alpha[None], self.grid, align_corners=True, padding_mode="border"
        )[0]
        self.occlusion = gaussian(projected, 56, 8) * self.rail
        # Use broad, upward- and right-facing areas instead of a contour
        # stroke. Keep skin, watch, lanyard and mid-torso out of the fill.
        a = gaussian(alpha, 18, 3)
        above = F.pad(a[:, :-55], (0, 0, 55, 0))
        right = F.pad(a[:, :, 54:], (0, 54))
        field = (a - 0.56 * above - 0.44 * right).clamp_min(0)
        side = 0.30 + 0.70 * smooth(self.columns.float(), 828, 1080)
        material = (surfaces.hair + surfaces.shoulder).clamp(0, 1)
        weight = (
            (field * 2.25).clamp(0, 1)
            * side
            * material
            * (1 - smooth(surfaces.skin, 0.02, 0.55))
        )
        weight *= 1 - smooth(self.rows, 0.47, 0.55)
        light = fg.new_tensor([-0.8, 2.5, 7.0])[:, None, None]
        out = linear((camera(fg) + light * weight / 255).clamp(0, 1))
        visible = self.occlusion * (1 - F.pad(alpha[:, :, 10:], (0, 10)))
        self.audit_light.append(
            torch.stack([visible.sum(), visible.max(), weight.max()])
        )
        return out

    def focus_background(self, bg):
        return super().focus_background(bg) * (1 - 0.34 * self.occlusion)


def main():
    base = json.loads(Path("../cities-motion-10mix-e2/Budapest.scene.json").read_text())
    assert base["treatment"]["name"] == "V10Mix-E2"
    assert digest("Budapest/plate.mp4") == base["plate_sha256"]
    for name, sha in base["source_assets"].items():
        if name != "trial.txt":
            assert digest(name) == sha, name
    jobs = []

    def factory(*args, **kwargs):
        jobs.append(Interaction(*args, **kwargs))
        return jobs[-1]

    render(
        "Budapest",
        finish_class=factory,
        extra_assets=("interaction_v10.py", *base["source_assets"]),
        treatment={
            **base["treatment"],
            "name": "V10Mix-E2-Light",
            "shadow_sigma": 56,
            "shadow_linear_loss": 0.34,
            "sky_rgb_levels": [-0.8, 2.5, 7.0],
        },
    )
    rows = torch.stack(jobs[0].audit_light).cpu().numpy()
    assert rows.shape == (COUNT, 3) and np.all(np.isfinite(rows)) and rows.min() > 0
    np.savetxt(
        "interaction.csv",
        rows,
        delimiter=",",
        header="visible_coverage,peak_shadow,peak_sky",
    )
    print("complete", flush=True)


if __name__ == "__main__":
    main()
