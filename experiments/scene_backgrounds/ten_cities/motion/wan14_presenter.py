"""Source-first Budapest integration, with the 13Mix water plate held fixed."""

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from integration import camera as motion
from scene_render.finish import camera, linear
from seine_finish import edge_width, gaussian, smooth
from treatment import COUNT, START, digest

TRIALS = {
    "D": "broad sky with restrained jaw and tungsten",
    "C": "full integration with broad sky fill",
    "A": "dusk fill",
    "B": "dusk fill, matte and wrap",
    "Mix": "full integration",
}
PARENT = "NearTram-B-wan13Mix"
SHA = "72d532c79763ffb1d96969a806ed83c072b15ff2d7b75b5de94d2b820aaba4c5"


def verify(version):
    assert version in TRIALS
    folder = Path("../cities-motion-" + PARENT)
    base = json.loads((folder / "Budapest.scene.json").read_text())
    assert base["treatment"]["name"] == PARENT and base["profile"]["scale"] == 1
    assert digest("Budapest/plate.mp4") == base["plate_sha256"] == SHA
    assert digest("Budapest/defocus.npy") == base["depth_sha256"]
    for name, sha in base["source_assets"].items():
        if name not in {"trial.txt", "motion_near.py"}:
            assert digest(name) == sha, name
    return base


def sub(x, dx, dy=0):
    # Look toward positive x/right, positive y/down. Replicate at the crop.
    h, w = x.shape[-2:]
    return F.pad(
        x, (max(0, -dx), max(0, dx), max(0, -dy), max(0, dy)), mode="replicate"
    )[:, max(0, dy) : max(0, dy) + h, max(0, dx) : max(0, dx) + w]


class Integration14:
    def configure_room(self):
        super().configure_room()
        self.stats = []
        self.xx = torch.arange(1920, device=self.device, dtype=torch.float32)[
            None, None, :
        ]
        self.yy = self.rows * 1079
        self.radius = ((self.xx - 959.5) / 1101) ** 2 + ((self.yy - 539.5) / 1101) ** 2

    def wrap_strength(self):
        return super().wrap_strength() if self.version == "A" else 0.0

    def sky_return(self, fg, a, bg, s):
        # Supersede V8's generic upward wrap with our current-frame fill.
        return fg

    def refine_alpha(self, source, alpha):
        a = super().refine_alpha(source, alpha)
        if self.version != "A":
            # The inherited matte already has an optical transition. Do not
            # spread residual stage colour into newly covered pixels.
            hair = (1 - smooth(self.yy, 159, 244)) * (
                1 - smooth(source.mean(0, keepdim=True), 0.20, 0.45)
            )
            w = 1 - 0.58 * self.history.motion
            a = torch.lerp(
                a, torch.lerp(gaussian(a, 1.0), gaussian(a, 2.0), hair), w
            ).clamp(0, 1)
        self.final_width = edge_width(a)
        return a

    def light(self, rgb, a, bg, normals, spill, original, s):
        fg = super().light(rgb, a, bg, normals, spill, original, s)
        # Derive fill from broad, subject-relative planes. Preserve highlights,
        # teeth, eye whites and the frontal key. These masks never replace RGB.
        x, y = self.xx, self.yy
        out = camera(fg)
        l = (out * self.weights).sum(0, keepdim=True)
        light = gaussian(l, 10, 2)
        soft = gaussian(a, 17, 3)
        sky = (soft - sub(soft, 0, -37)).clamp(0, 1)
        side = (soft - sub(soft, 36)).clamp(0, 1)
        other = (soft - sub(soft, -36)).clamp(0, 1)
        head = 1 - smooth(y, 400, 478)
        dark = 1 - smooth(light, 0.21, 0.51)
        face = smooth(s.skin, 0.05, 0.55) * head * smooth(y, 166, 219)
        plane = 0.38 + 0.62 * smooth((x - 927).abs(), 32, 117)
        fill = (
            face * plane * (1 - smooth(light, 0.28, 0.55)) * smooth(light, 0.09, 0.19)
        )
        hair = (1 - smooth(y, 162, 247)) * dark * (1 - smooth(s.skin, 0.08, 0.42))
        fabric = (
            smooth(y, 374, 465)
            * (1 - smooth(y, 570, 700))
            * dark
            * (1 - smooth(s.skin, 0.05, 0.34))
        )

        # Keep navy dye. Already-blue wool should gain diffuse luminance,
        # not another blue cast. Add sky colour to shadowed skin separately.
        def tint(r, g, b):
            return out.new_tensor([r, g, b])[:, None, None] / 255

        out = out + fill * tint(-6.0, 3.2, 14.5)
        crown = hair * (0.32 + 0.68 * sky)
        cloth = fabric * (sky + 0.34 * (side + other)).clamp(0, 1)
        out = out + crown * tint(4.0, 6.0, 9.0) + cloth * tint(10.0, 10.5, 11.5)
        # Soft directional grazing return. The tram blocks the bridge during
        # its passage and has its own existing measured window field.
        slim = gaussian(a, 3.1)
        up = (slim - sub(slim, 0, -7)).clamp(0, 1)
        right = (slim - sub(slim, 7)).clamp(0, 1)
        rim = up * (hair + fabric) * (1 - smooth(y, 500, 635))
        warm = (
            right * (1 - smooth(y, 518, 662)) * (1 - self.shade if self.active else 1.0)
        )
        out = out + rim * tint(8.0, 12.0, 17.0) + warm * tint(12.0, 6.0, 1.0)
        if self.version in ("C", "D"):
            balanced = self.version == "D"
            # Calibrate a broad return over lit wool and hair in display
            # levels. Preserve the underlying weave and native hair detail.
            near_sky = (sky * 1.4 + 0.28 * (side + other) + 0.36).clamp(0, 1)
            shoulder = fabric * near_sky * smooth((x - 930).abs(), 115, 196)
            out = (
                out
                + shoulder * tint(13.5, 10.0, 5.0)
                + hair * (tint(2.5, 1.8, 0.6) if balanced else tint(4.0, 2.5, 0.0))
            )
            # Dark skin has a different reflectance from neutral ironwork.
            # Limit the strongest shift to the sides of the jaw and temples.
            # Keep changing mouth shapes, eyes and teeth outside that mask.
            profile = gaussian(a, 36, 6)
            outer = (profile - 0.5 * sub(profile, 63) - 0.5 * sub(profile, -63)).clamp(
                0, 0.38
            ) / 0.38
            lateral = smooth((x - 930).abs(), 28, 74)
            lower = smooth(y, 245, 290) * (1 - smooth(y, 410, 460))
            dusk = (1 - smooth(light, 0.30, 0.52)) * smooth(light, 0.085, 0.22)
            shade = gaussian(face * dusk * (0.4 + 0.60 * outer) * lateral * lower, 7, 2)
            out = out + shade * (
                tint(-2.0, 6.5, 7.5) if balanced else tint(-12.0, 7.0, 32.0)
            )
            out = out + face * (0.24 + 0.76 * plane) * (
                tint(-1.0, 1.5, 2.0) if balanced else tint(-3.0, 1.0, 5.0)
            )
            # Broader tungsten shoulder return with a hidden source while
            # the tram fills the far side. No lighting on the chest logo.
            tungsten = (
                side
                * (1 - smooth(y, 525, 635))
                * (1 - self.shade if self.active else 1.0)
            )
            out = out + tungsten * (
                tint(8.0, 4.0, 1.0) if balanced else tint(16.0, 7.0, 0.4)
            )
        if self.version != "A":
            # Live plate includes the passing tram, unlike the fixed V11C
            # sample used by the inherited colour calibration.
            local = sub(gaussian(bg, 19, 4), self.p.x)
            value = (local * self.weights).sum(0, keepdim=True)
            wrap = (gaussian(1 - a, 2.4) * 2).clamp(0, 1) * (
                0.10 + 0.09 * smooth(value, 0.05, 0.32)
            )
            fg = linear(out.clamp(0, 1))
            if hasattr(self, "optical_wrap"):
                out = camera(self.optical_wrap(fg, a, bg, local, wrap))
            else:
                out = camera(fg + wrap * (local - fg).clamp_min(0))
        if self.version in ("C", "D", "Mix"):
            # Attenuate low-amplitude noise without smoothing text and knit.
            low = gaussian(out, 0.82)
            residual = out - low
            weak = 1 - smooth(residual.abs().amax(0, keepdim=True), 0.013, 0.047)
            out = out - 0.34 * weak * residual * smooth(a, 0.76, 0.99)
            # Source sweater measured slightly lighter than cast iron.
            toe = (
                smooth(y, 405, 510)
                * smooth(s.cloth, 0.08, 0.64)
                * (1 - smooth(l, 0.08, 0.21))
            )
            out = out - toe * tint(1.7, 1.8, 2.0)
            # Penumbra from bridge-side light. Restrict to the projecting
            # stone and pavement. Use the original key shadow on the iron.
            cover = sub(a, -self.p.x)
            self.cast = gaussian(sub(cover, 78, -56), 57, 8)
            self.near = gaussian(cover, 34, 4)
        self.stats.append(
            torch.stack([*self.final_width, fill.mean(), rim.mean(), warm.mean()])
        )
        return linear(out.clamp(0, 1))

    def focus_background(self, bg):
        out = super().focus_background(bg)
        if self.version in ("C", "D", "Mix"):
            stone = smooth(self.yy, 982 - 0.032 * self.xx, 994 - 0.032 * self.xx)
            iron = self.rail * self.near
            # Existing V10 interaction already removes key light behind the
            # subject. Limit additional occlusion on the exposed iron.
            out = out * (1 - 0.095 * iron - 0.15 * stone * self.cast)
        return out

    def lens14(self, frame, index):
        # Single highlight spread, one shared warp including the original
        # zoom and pan. Radial displacement peaks at ~1.2 px in the corners.
        lamp = smooth(frame.amax(0, keepdim=True), 0.45, 0.92) * frame
        scatter = 0.68 * gaussian(lamp, 4) + 0.32 * gaussian(lamp, 16, 4)
        frame = (frame + 0.135 * (scatter - lamp)) * (1 - 0.054 * self.radius**1.5)
        z, dx, dy = motion((index - START) / 25)
        r = (1 + 0.0011 * self.radius) / z
        grid = torch.stack(
            ((self.xx - 959.5 - dx) * r / 960, (self.yy - 539.5 - dy) * r / 540), dim=-1
        )
        frame = F.grid_sample(
            frame[None],
            grid,
            mode="bicubic",
            padding_mode="border",
            align_corners=False,
        )[0].clamp_min(0)
        y = (camera(frame) * self.weights).sum(0, keepdim=True)
        self.sensor = (1.09 + 0.28 * (1 - smooth(y, 0.18, 0.63))) * (
            1 - smooth(y, 0.84, 0.99)
        )
        return frame

    def report(self):
        a = torch.stack(self.stats).cpu().numpy()
        assert a.shape == (COUNT, 5) and np.isfinite(a).all()
        np.savetxt(
            "integration.csv",
            a,
            delimiter=",",
            header="matte_left,matte_right,fill,sky,bridge",
        )
