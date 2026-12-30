"""V25, original English, V24Mix camera, speech and motion assets."""

import json
from pathlib import Path

import numpy as np
import torch
from cheek import ROI, support
from treatment import (
    BASE,
    COUNT,
    SOURCE,
    START,
    Session,
    blur,
    digest,
    direct,
    position,
    ramp,
)
from variants import CONTROL, London24, patch
from wall import Weathered


def tint(fg, alpha, x, y, weights):
    r, g, b = fg.split(1)
    l = (fg * weights).sum(0, keepdim=True)
    # Only reduce cyan contamination inside the left temple.
    temple = (
        patch(x, y, 102, 160, 27, 82)
        * ramp(0.5 * (g + b) - r, 0.0008, 0.014)
        * (1 - ramp(l, 0.10, 0.21))
        * alpha
    )
    # Iris-only chroma adjustment. Suppress the violet component on dark
    # samples, protect highlights, whites and warm skin during blinks.
    iris = patch(x, y, 159, 207, 14, 9) + patch(x, y, 250, 202, 14, 9)
    violet = (
        ramp(b - g, 0.002, 0.019)
        * (1 - ramp(l, 0.061, 0.134))
        * (1 - ramp(r - b, 0.005, 0.034))
    )
    warm = patch(x, y, 196, 143, 66, 35) * ramp(r - b, 0.04, 0.15)
    return fg + (0.86 * temple + 0.73 * iris * violet - 0.072 * warm) * (l - fg)


def diffuse_card(rgb, x, y):
    # Estimate light from the paper on either side of the curved cast shadow.
    # Normalize by paper coverage so the fingers and dark ink never enter the
    # estimate. Apply a gain to the original print instead of blurring it.
    r, g, b = rgb.split(1)
    card = (1 - ramp(abs(x), 45, 52)) * ramp(y, -1, 5) * (1 - ramp(y, 68, 79))
    card *= 1 - ramp(x, 19, 29) * ramp(y, 44, 53)
    paper = (
        card
        * ramp(g, 0.03, 0.070)
        * (1 - ramp(r - b, 0.002, 0.052))
        * (1 - ramp(b - g, 0.145, 0.255))
    )

    def field(q):
        return blur(blur(q, 13), 11)

    denom = field(paper).clamp_min(0.08)
    # Keep a monotonic response across the penumbra. Ink is protected by
    # position on the card, not a brightness threshold on the shadow edge.
    level = field(g * paper) / denom
    broad = blur(blur(g * paper, 31), 29) / blur(blur(paper, 31), 29).clamp_min(0.12)
    printed = (1 - ramp(x, -21, -10)) * ramp(y, 6, 12) * (1 - ramp(y, 45, 49))
    printed = torch.maximum(printed, (1 - ramp(x, -8, 4)) * ramp(y, 54, 61))
    cover = paper * ramp(denom, 0.10, 0.48)
    shadow = (1 - ramp(level, 0.23, 0.53)) * ramp(
        field((b - g) * paper) / denom, 0.001, 0.024
    )
    # Lift the dim area under text as a field. Keep actual letter contrast.
    neutral = rgb + torch.cat([0.08 * (g - r), torch.zeros_like(g), 0.91 * (g - b)])
    print_lift = (0.35 - level).clamp(0, 0.20)
    ink = neutral + print_lift
    # Diffuse just the blank paper, retaining natural self-shading at edges.
    blank = 0.34 + 0.22 * (broad - 0.26) + 0.14 * (g - level)
    blank = blank.expand_as(rgb) + 0.11 * (neutral - g)
    fill = torch.lerp(blank, ink, printed)
    return torch.lerp(rgb, fill, shadow * cover)


class London25(London24):
    def prepare(self, options):
        # V23 option I draws the falling leaves. Keep shared movement (F)
        # and the branch already in the plate.
        super().prepare(options.replace("I", ""))

    def prepare25(self):
        self.setup("ABCDF")
        self.repair = Weathered()
        self.branch = np.load("branch.npz")["change"]
        assert self.branch.shape == (COUNT, 198, 352, 4)
        self.coverage = self.branch[:, :, :, 3].astype("uint8")
        self.detail = torch.as_tensor(np.load("aligned.npy"), device=self.device)
        self.mask = torch.as_tensor(support(), device=self.device)

    def frame(self, src, mask, plate, normals, tiles, index, *args):
        plate = plate.copy()
        roi = plate[:198, 100:452]
        roi[:] = np.clip(roi + self.branch[index - START, :, :, :3], 0, 255)
        return super().frame(src, mask, plate, normals, tiles, index, *args)

    def detail_filter(self, index, source):
        u, v = position(self)
        region = source[:, v : v + 416, u : u + 416][:, ROI[0], ROI[1]]
        clean = region.clone()
        super().detail_filter(index, source)
        # Replace V24's attenuated contribution in the right cheek only.
        # Average luminance residuals, never adjacent RGB frames.
        restored = clean + self.detail[index - START] / 255
        lum = (restored * self.weights).sum(0, keepdim=True)
        glint = (lum - blur(lum, 5)).clamp_min(0)
        target = restored - 0.30 * glint * ramp(glint, 0.003, 0.023)
        region.lerp_(target.clamp(0, 1), self.mask)
        return source

    def light(self, rgb, alpha, bg, *args):
        fg = super().light(rgb, alpha, bg, *args)
        x, y = self.coords()
        fg = tint(fg, alpha, x, y, self.weights)
        cx, cy = self.card[self.frame_id - START]
        card = fg[:, 830:1030, 835:1070]
        dx = self.columns[:, :, 835:1070] * self.p.scale + self.p.x - float(cx)
        dy = (
            self.rows[:, 830:1030] * (self.shape[0] - 1) * self.p.scale
            + self.p.y
            - float(cy)
        )
        card.copy_(diffuse_card(card, dx, dy))
        return fg


def run():
    ref = json.loads(Path("../london-e5-v24/V24Mix.scene.json").read_text())
    assert ref["profile"]["scale"] == 0.85 and COUNT == 375
    assert digest("cache/audit.json") == ref["restoration"]["audit_sha256"]
    assert digest("badge.npy") == ref["trial"]["badge"]
    assert digest("warehouse.png") == ref["trial"]["atlas"]
    session = Session(
        BASE, "V19Mix", SOURCE, "cuda", start=START, finish_class=London25
    )
    session.finish.prepare25()
    session.plate = CONTROL / "V23H-plate.mp4"
    assert digest(session.plate) == ref["plate_sha256"]
    session.audit.update(
        scene="V25",
        plate_sha256=digest(session.plate),
        restoration=ref["restoration"],
        trial={
            "control": "V24Mix-Quiet",
            "branch": digest("branch.npz"),
            "detail": digest("aligned.npy"),
            "cheek": 0.80,
            "frames": 5,
            "highlight": 0.30,
            "falling_leaves": False,
        },
    )
    with session:
        session.render(Path("V25.mp4"), START, START + COUNT, output_writer=direct)
    for k, v in ref.items():
        if k not in ("scene", "trial") and session.audit[k] != v:
            raise ValueError(k)
    Path("V25.scene.json").write_text(json.dumps(session.audit, indent=2))


if __name__ == "__main__":
    run()
