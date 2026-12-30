"""London V23. Reuse V22Pier's original English assets and delivery path."""

import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from trials import (
    BASE,
    COUNT,
    FIRST,
    RATE,
    SOURCE,
    START,
    London,
    Session,
    Treatment,
    baseline,
    blur,
    center_index,
    digest,
    direct,
    ramp,
)

BASE_DIR = Path("../london-e5-v22")
OPTIONS = {"V23" + k: k for k in "ABCDEFG"}
OPTIONS["V23Mix"] = "ABCDEG"
OPTIONS["V23All"] = "ABCDEFG"
OPTIONS["V23H"] = "ABCDEFGH"
OPTIONS["V23I"] = "ABCDEFGHI"


def position(shot):
    return shot.track[center_index(shot.frame_id, RATE) - FIRST][:2]


def attenuate(clean, restored):
    # V21 already gates its residual on motion, eyes and mouth. Retain precisely
    # the same support. Reduce the contribution where source detail is strong.
    y = clean.mean(0, keepdim=True)
    power = blur((y - blur(y, 5)).square(), 9).sqrt()
    frac = 0.70 - 0.24 * ramp(power, 0.018, 0.058)
    frac[:, 330:] *= 0.22 / (0.35 * 0.70)
    return clean + (restored - clean) * frac


def sky_change(t):
    def ease(v):
        a = min(1, max(0, v))
        return a * a * (3 - 2 * a)

    return ease((t - 8.6) / 3.7) - 0.67 * ease((t - 12.3) / 2.9)


class Study(London):
    def prepare(self, options):
        self.options = options
        if "I" in options:
            from fall import Leaves

            self.leaves = Leaves()
        self.configure("ABCDP")
        if "G" in options:
            self.coverage = np.load("sheltered.npy", mmap_mode="r")
            assert self.coverage.shape == (COUNT, 198, 352)
        self.source_filter = self.detail_filter
        self.cached = Treatment(
            "V21", json.loads(Path("cache/audit.json").read_text()), self.device
        )

    def detail_filter(self, index, source):
        if "B" not in self.options:
            return self.cached(index, source)
        x, y = position(self)
        part = source[:, y : y + 416, x : x + 416]
        original = part.clone()
        self.cached(index, source)
        part.copy_(attenuate(original, part))
        return source

    def coords(self):
        x, y = position(self)
        return self.columns - x, self.rows * (self.shape[0] - 1) - y

    def refine_alpha(self, source, alpha):
        if "C" not in self.options:
            return alpha
        x, y = self.coords()
        hair = (1 - ramp(y, 126, 188)) * (1 - ramp(abs(x - 205), 114, 146))
        # Source-guided fractional coverage with limited closure of tiny notches.
        l = (source * self.weights).sum(0, keepdim=True)
        edge = blur(alpha, 5)
        dark = ramp(blur(l, 7) - l, -0.01, 0.09)
        closed = -F.max_pool2d(-F.max_pool2d(alpha, 5, 1, 2), 5, 1, 2)
        fine = (
            0.50 * alpha
            + 0.50 * edge
            + 0.16 * dark * (closed - alpha)
            + 0.22 * (dark - 0.5) * 4 * edge * (1 - edge)
        ).clamp(0, 1)
        a = torch.lerp(alpha, fine, hair)
        # Approximate shutter coverage along measured motion on hand contours only.
        if self.history.grid is not None:
            v = (self.history.grid[0] - self.history.uv).clamp(-0.006, 0.006)

            def tap(sign):
                return F.grid_sample(
                    a[None],
                    (self.history.uv + sign * v)[None],
                    align_corners=False,
                    padding_mode="border",
                )[0]

            hand = ramp(y, 600, 720) * (1 - ramp(abs(x - 220), 222, 315))
            a = torch.lerp(
                a, (tap(-0.24) + tap(0.24)) * 0.5, 0.42 * hand * self.history.motion
            )
        return a

    def light(self, rgb, alpha, bg, *args):
        fg = super().light(rgb, alpha, bg, *args)
        if "A" not in self.options and "C" not in self.options:
            return fg
        x, y = self.coords()

        def patch(cx, cy, rx, ry):
            return 1 - ramp(((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2, 0.09, 1)

        r, _g, b = fg.split(1)
        l = blur((fg * self.weights).sum(0, keepdim=True), 11)
        if "A" in self.options:
            # Fill the darker lower cheek, keeping upper cheek and nose modeling.
            skin = ramp(blur(r - b, 7), -0.018, 0.039)
            cheek = patch(269, 280, 61, 59) * (1 - ramp(l, 0.22, 0.43))
            jaw = patch(200, 402, 103, 55) * (1 - ramp(l, 0.14, 0.28))
            forehead = patch(201, 141, 93, 43)
            shine = (forehead + patch(198, 248, 36, 33)) * ramp(l, 0.34, 0.60)
            ev = skin * (0.305 * cheek + 0.29 * jaw - 0.087 * forehead - 0.09 * shine)
            fg = fg * torch.exp2(ev)
            badge = (
                patch(242, 801, 105, 95)
                * ramp(b - r, 0.017, 0.060)
                * (1 - ramp(l, 0.07, 0.16))
            )
            fg += badge * (0.21 * fg + 0.23 * (blur(fg, 13) - fg).clamp(-0.024, 0.024))
        if "C" in self.options:
            # Optical edge response stays in source space. Protect saturated blues.
            edge = alpha * (1 + F.max_pool2d(-alpha, 17, 1, 8))
            dark = (1 - ramp(l, 0.08, 0.21)) * (1 - ramp(b, 0.14, 0.33))
            rim = blur(edge, 5) * dark
            red, green, blue = fg.split(1)
            spill = (blue - 1.055 * green).clamp_min(0) * rim * 0.53
            fg = torch.cat([red + 0.09 * spill, green + 0.06 * spill, blue - spill])
            h, w = self.resize
            crop = bg[:, self.p.y : self.p.y + h, self.p.x : self.p.x + w]
            local = F.avg_pool2d(crop, 4, 4, ceil_mode=True)
            # Replicate the partial plate at the right edge of the presenter crop.
            fill = F.pad(
                blur(local, 5),
                (0, (w + 3) // 4 - local.shape[2], 0, 0),
                mode="replicate",
            )
            bounce = F.interpolate(
                fill[None], self.shape, mode="bilinear", align_corners=False
            )[0]
            fg += 0.052 * rim * (bounce - fg).clamp(-0.045, 0.045)
        return fg

    def finish_noise(self, noise, layer_alpha, x, y):
        base = super().finish_noise(noise, layer_alpha, x, y)
        if "E" not in self.options:
            return base
        # Modulate the plate component only. Match variance after spatial filtering.
        w = torch.ones_like(base[:1])
        h, b = layer_alpha.shape[-2:]
        w[:, y : y + h, x : x + b] -= layer_alpha
        lum = (base * self.weights).sum(0, keepdim=True)
        kernel = lum.new_tensor([0.14, 0.72, 0.14])
        filt = (
            F.conv2d(lum[None], torch.outer(kernel, kernel)[None, None], padding=1)[0]
            / kernel.square().sum()
        )
        return torch.lerp(base, filt + 1.55 * (base - lum), w)

    def expose_frame(self, composite, index):
        if "F" not in self.options:
            return composite
        t = (index - START) / 25
        if "I" in self.options:
            self.leaves.draw(composite,t)
        sky = sky_change(t)
        # A single shared subpixel move in linear light before grain.
        dx = 0.82 * math.sin(0.61 * t) + 0.25 * math.sin(1.34 * t)
        dy = 0.56 * math.sin(0.84 * t) + 0.24 * math.sin(0.37 * t)
        h, w = self.shape
        theta = composite.new_tensor([[0.9976, 0, 2 * dx / w], [0, 0.9976, 2 * dy / h]])
        grid = F.affine_grid(theta[None], (1, 3, h, w), align_corners=False)
        result = F.grid_sample(
            composite[None],
            grid,
            mode="bicubic",
            padding_mode="border",
            align_corners=False,
        )[0]
        return (
            result
            * 2 ** (-0.105 * sky)
            * result.new_tensor([1 - 0.008 * sky, 1, 1 + 0.009 * sky])[:, None, None]
        )


def run(name):
    options = OPTIONS[name]
    prev = json.loads((BASE_DIR / "V22Pier.scene.json").read_text())
    assert (
        COUNT == 375
        and prev["profile"] == baseline()["profile"]
        and prev["profile"]["scale"] == 0.85
    )
    assert digest("cache/audit.json") == prev["restoration"]["audit_sha256"]
    assert digest("../london-e5-v21/track.json") == digest(
        BASE_DIR / "track-check.json"
    )
    assert digest("coverage.npy") == prev["trial"]["coverage"]
    assert digest("V22D-plate.mp4") == prev["plate_sha256"]
    session = Session(BASE, "V19Mix", SOURCE, "cuda", start=START, finish_class=Study)
    session.finish.prepare(options)
    key = "H" if "H" in options else "".join(k for k in "DG" if k in options)
    session.plate = Path("V23" + key + "-plate.mp4" if key else "V22D-plate.mp4")
    coverage = "sheltered.npy" if "G" in options else "coverage.npy"
    session.audit.update(
        scene=name,
        plate_sha256=digest(session.plate),
        restoration=prev["restoration"],
        trial={
            "control": "V22Pier",
            "flags": options,
            "plate": session.plate.name,
            "coverage": digest(coverage),
            "detail_max": [0.42, 0.22] if "B" in options else [0.6, 0.35],
        },
    )
    with session:
        session.render(Path(name + ".mp4"), START, START + COUNT, output_writer=direct)
    for k, v in prev.items():
        if k not in ("scene", "plate_sha256", "trial") and session.audit[k] != v:
            raise ValueError(k)
    Path(name + ".scene.json").write_text(json.dumps(session.audit, indent=2))


if __name__ == "__main__":
    run(sys.argv[1])
