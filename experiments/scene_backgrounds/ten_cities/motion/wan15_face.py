"""Independent tracked illumination studies on original English Budapest 14D."""

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scene_render.finish import camera
from seine_finish import gaussian, smooth
from treatment import COUNT, START, digest, position

PARENT15 = "NearTram-B-wan14D"
TRIALS15 = {
    "A": "reduce frontal key and sheen",
    "B": "diffuse upper-sky and ground fill",
    "C": "tram and bridge-side return",
    "Mix": "balanced key, fill and moving return",
}


def check_parent(variant, base):
    assert variant in TRIALS15
    root = Path("../cities-motion-" + PARENT15)
    meta = json.loads((root / "Budapest.scene.json").read_text())
    assert meta["treatment"]["name"] == PARENT15
    for name in ("plate_sha256", "depth_sha256", "profile", "analysis", "start"):
        assert meta[name] == base[name], name
    for name, sha in meta["source_assets"].items():
        if name != "trial.txt":
            assert digest(root / name) == sha, name
            if name != "motion_near.py":
                assert digest(name) == sha, name
    return meta


class Face15:
    def configure_room(self):
        super().configure_room()
        self.exposures = []
        self.axis = torch.arange(416, device=self.device, dtype=torch.float32)
        self.strengths = {
            "A": (1, 0, 0),
            "B": (0, 1, 0),
            "C": (0, 0, 1),
            "Mix": (0.92, 0.78, 0.82),
        }[self.study15]

    def light(self, rgb, a, bg, normals, spill, original, s):
        fg = super().light(rgb, a, bg, normals, spill, original, s)
        x0, y0 = position(self)
        assert x0 >= 0 and y0 >= 0 and x0 + 416 <= 1920 and y0 + 416 <= 1080
        area = np.s_[:, y0 : y0 + 416, x0 : x0 + 416]
        x = self.axis[None, None, :]
        y = self.axis[None, :, None]

        def patch(cx, cy, rx, ry, core=0.05):
            return 1 - smooth(((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2, core, 1)

        def stops(r, g, b):
            return fg.new_tensor((r, g, b))[:, None, None]

        # The track is anchored in original source pixels, ahead of placement
        # and the one shared lens. Use large low-frequency illumination fields.
        face = fg[area]
        luma = (camera(face) * self.weights).sum(0, keepdim=True)
        low = gaussian(luma, 12, 2)
        skin = gaussian(s.skin[area], 6, 2)
        mask = smooth(skin, 0.035, 0.48) * smooth(a[area], 0.84, 0.999)
        mask *= (
            smooth(y, 79, 123)
            * (1 - smooth(y, 366, 407))
            * (1 - smooth(abs(x - 209), 111, 145))
        )
        # Give moving eyelids, sclera, lip shapes and teeth a wide holdout.
        eyes = patch(153, 207, 55, 35, 0.49) + patch(252, 207, 55, 35, 0.49)
        mouth = patch(203, 311, 82, 57, 0.54)
        protected = torch.maximum(eyes, mouth).clamp(0, 1)
        # Use existing normals at a broad scale, to avoid transferring pores
        # into the lighting. Normal y increases toward upward-facing planes.
        left, n = normals
        n = torch.as_tensor(n.copy(), device=fg.device).permute(2, 0, 1).float()
        xy = F.interpolate(
            n[None, :2], (1080, 1080), mode="bilinear", align_corners=False
        )[0]
        nx, ny = (
            gaussian(xy[:, y0 : y0 + 416, x0 - left : x0 - left + 416], 13, 2)
            .clamp(-1, 1)
            .split(1)
        )
        key, fill, return_light = self.strengths
        front = patch(203, 210, 147, 190)
        hot = patch(202, 139, 101, 58) + patch(201, 246, 43, 52)
        diffuse = smooth(low, 0.31, 0.58)
        # A. Suppress broad front-facing highlights while retaining the
        # warm key and original surface detail. Gains are in linear stops.
        ev = -key * (0.155 * front + 0.19 * hot) * diffuse * (1 - 0.35 * nx.abs())
        gains = ev * stops(1.06, 1.0, 0.92)
        # B. Soft skylight on cheek planes, a weaker neutral pavement bounce
        # below the jaw. Maintain facial modelling across the midline.
        cheek = patch(134, 266, 85, 107) + patch(279, 266, 87, 107)
        lower = patch(215, 355, 110, 65)
        shadows = (1 - smooth(low, 0.27, 0.53)) * smooth(low, 0.085, 0.20)
        sky = cheek * (0.76 + 0.24 * ny + 0.13 * nx).clamp(0.38, 1.0)
        gains += (
            fill
            * shadows
            * (sky * stops(0.235, 0.335, 0.39) + lower * stops(0.19, 0.225, 0.234))
        )
        # C. The generated tram windows pass behind the head, replacing
        # the subdued bridge return during real occlusion. No clock pulses.
        L, R, shade = (
            (self.left, self.right, self.shade) if self.active else (0.0, 0.0, 0.0)
        )
        right = smooth(x, 239, 330) * (0.68 + 0.5 * nx).clamp(0.38, 1)
        west = smooth(174 - x, 0, 82) * (0.68 - 0.5 * nx).clamp(0.38, 1)
        source = right * (1 - shade) * stops(0.245, 0.118, 0.022)
        source += (west * L + right * R) * stops(1.12, 0.72, 0.29)
        gains += return_light * (
            source - shade * (right + west) * stops(0.068, 0.092, 0.12)
        )
        # Stabilize only illumination. No resampling or averaging of the face.
        evmap = F.pad(gains * mask, (x0, 1920 - x0 - 416, y0, 1080 - y0 - 416))
        stable = self.history.stabilize("wan15_ev", evmap, 0.55, 0.045)[area]
        stable = stable.clamp(-0.38, 0.42) * (1 - protected) * smooth(mask, 0, 0.25)
        adjusted = face * torch.exp2(stable)
        change = (adjusted - face).abs().amax(0, keepdim=True)
        self.exposures.append(
            torch.stack(
                [
                    stable.amin(),
                    stable.amax(),
                    stable.abs().mean(),
                    (change * (protected == 1)).amax(),
                    (change * (mask == 0)).amax(),
                ]
            )
        )
        fg[area] = adjusted
        assert self.frame_id == START + len(self.exposures) - 1
        return fg

    def report(self):
        super().report()
        data = torch.stack(self.exposures).cpu().numpy()
        assert data.shape == (COUNT, 5) and np.isfinite(data).all()
        assert np.all(data[:, 3:] == 0) and np.all(data[:, 2] > 0)
        np.savetxt(
            "face.csv",
            data,
            delimiter=",",
            header="min_ev,max_ev,mean_abs_ev,max_protected_delta,max_outside_delta",
        )
