"""V24 ablations on the unchanged V23I shot. All lighting is linear RGB."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from fall import FALLS, Fall, Leaves
from treatment import (
    BASE,
    COUNT,
    SOURCE,
    START,
    Session,
    Study,
    blur,
    digest,
    direct,
    position,
    ramp,
)

EVENTS = (
    Fall(0.93, 2.52, 245, 63, 27, 40, 0.7, 1.06),
    Fall(4.45, 2.25, 317, 76, 23, 37, 2.4, -1.27),
    FALLS[2],  # retain the foreground pass over the elbow
)
CONTROL = Path("../london-e5-v23")
CUTS = {"V24" + k: k for k in "ABCDE"}
CUTS["V24Mix"] = "ABCDEF"


def patch(x, y, cx, cy, rx, ry):
    return 1 - ramp(((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2, 0.12, 1)


def neutralize(fg, alpha, x, y, weights):
    r, _g, b = fg.split(1)
    l = (fg * weights).sum(0, keepdim=True)
    # Include the interior front hairline but stop above the brow/eyes.
    top = (1 - ramp(y, 130, 163)) * (1 - ramp(abs(x - 206), 105, 138))
    temple = patch(x, y, 108, 170, 33, 70)
    hair = torch.maximum(top, temple) * (1 - ramp(l, 0.076, 0.19))
    rim = alpha * (1 + F.max_pool2d(-alpha, 31, 1, 15))
    sleeve = blur(rim, 5) * ramp(y, 425, 506) * (1 - ramp(b, 0.098, 0.23))
    cool = ramp(b - r, 0.001, 0.016)
    amount = cool * torch.maximum(0.78 * hair, 0.58 * sleeve) * alpha
    return fg + amount * (l - fg)


def card_light(fg, x, y):
    # x,y in delivery pixels relative to the boundary between print and paper.
    # The occluded fingertips are warm, paper in shadow is violet. Estimate the
    # light field only on visible paper. Leave dark ink, blue panel and QR alone.
    r, g, b = fg.split(1)
    card = (1 - ramp(abs(x), 46, 53)) * ramp(y, -2, 6) * (1 - ramp(y, 69, 79))
    card *= 1 - ramp(x, 20, 29) * ramp(y, 43, 52)
    paper = (
        ramp(g, 0.028, 0.085)
        * (1 - ramp(r - b, 0.01, 0.055))
        * (1 - ramp(b - g, 0.15, 0.29))
    )
    shade = ramp(blur(b - g, 5), 0.013, 0.072) * (1 - ramp(blur(g, 5), 0.20, 0.48))
    weight = card * paper

    # Normalized low-frequency shadow estimate, approximately 7 delivery px
    # sigma. Retain fine lettering and keep contact-darkening where occluded.
    def low(v):
        return blur(blur(v, 21), 19)

    diffuse = low(shade * weight) / low(weight).clamp_min(0.12)
    ev = weight * (0.30 * shade + 0.24 * (shade - diffuse))
    cast = (0.34 * weight * shade) * (b - g).clamp(0, 0.13)
    return (fg + torch.cat([0.24 * cast, 0.30 * cast, -0.63 * cast])) * torch.exp2(ev)


class London24(Study):
    def setup(self, flags):
        self.cut = flags
        self.prepare("ABCDEFGHI")
        if "E" in flags:
            self.leaves = Leaves(events=EVENTS)
        if "B" in flags:
            self.card = np.load("badge.npy")
            assert self.card.shape == (COUNT, 2)
        if "D" in flags:
            from masonry import Repair

            self.repair = Repair()
            self.flags = self.flags.replace("P", "")  # Repair seats the bracket first

    def frame(self, src, mask, plate, normals, tiles, index, *args):
        if "D" in self.cut:
            plate = self.repair(plate)
        return super().frame(src, mask, plate, normals, tiles, index, *args)

    def detail_filter(self, index, source):
        if "C" not in self.cut:
            return super().detail_filter(index, source)
        u, v = position(self)
        part = source[:, v : v + 416, u : u + 416]
        original = part.clone()
        super().detail_filter(index, source)
        x, y = self.coords()
        cheek = patch(x[:, :, :416] + u, y[:, :416] + v, 270, 266, 57, 47)
        part.add_((original - part) * (0.48 * cheek))
        return source

    def light(self, rgb, alpha, bg, *args):
        fg = super().light(rgb, alpha, bg, *args)
        x, y = self.coords()
        if "A" in self.cut:
            fg = neutralize(fg, alpha, x, y, self.weights)
        if "C" in self.cut:
            skin = ramp(fg[:1] - fg[2:], 0.025, 0.11)
            fg += (
                0.04
                * skin
                * patch(x, y, 203, 140, 85, 41)
                * (fg - (fg * self.weights).sum(0, keepdim=True))
            )
        if "B" in self.cut:
            cx, cy = self.card[self.frame_id - START]
            # Convert tracked card from V23I delivery to the source crop.
            roi = fg[:, 830:1030, 835:1070]
            xx = self.columns[:, :, 835:1070] * self.p.scale + self.p.x - float(cx)
            yy = (
                self.rows[:, 830:1030] * (self.shape[0] - 1) * self.p.scale
                + self.p.y
                - float(cy)
            )
            roi.copy_(card_light(roi, xx, yy))
        return fg


def render(name):
    control = json.loads((CONTROL / "V23I.scene.json").read_text())
    flags = CUTS[name]
    assert COUNT == 375 and control["profile"]["scale"] == 0.85
    assert digest("cache/audit.json") == control["restoration"]["audit_sha256"]
    assert digest("sheltered.npy") == control["trial"]["coverage"]
    session = Session(
        BASE, "V19Mix", SOURCE, "cuda", start=START, finish_class=London24
    )
    session.finish.setup(flags)
    session.plate = CONTROL / "V23H-plate.mp4"
    assert digest(session.plate) == control["plate_sha256"]
    session.audit.update(
        scene=name,
        plate_sha256=digest(session.plate),
        restoration=control["restoration"],
        trial={
            "control": "V23I",
            "flags": flags,
            "coverage": digest("sheltered.npy"),
            "badge": digest("badge.npy") if "B" in flags else None,
            "atlas": digest("warehouse.png") if "D" in flags else None,
        },
    )
    with session:
        session.render(Path(name + ".mp4"), START, START + COUNT, output_writer=direct)
    for key, value in control.items():
        if key not in ("scene", "trial") and session.audit[key] != value:
            raise ValueError(key)
    Path(name + ".scene.json").write_text(json.dumps(session.audit, indent=2))


if __name__ == "__main__":
    render(sys.argv[1])
