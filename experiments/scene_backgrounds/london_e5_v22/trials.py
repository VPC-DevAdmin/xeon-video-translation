"""Isolated London E5 treatments. All use V21's immutable source and face cache."""

import json
import subprocess as sp
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pier
import torch
from crop import BASE, COUNT, FIRST, RATE, SOURCE, START, baseline, center_index, digest
from render import Treatment
from scene_render.finish import Finish, blur
from scene_render.media import writer
from scene_render.session import Session

VARIANTS = {
    **{f"V22{k}": k for k in "ABCDE"},
    "V22Mix": "ABCDE",
    "V22Select": "ABCD",
    "V22Pier": "ABCDP",
}
GAIN = 1.80


@contextmanager
def direct(path, shape, watermark=None, *, fine=False):
    """Single Rec.709 conversion and encode, preserving delivery frame selection."""
    assert not watermark and fine and shape == (1080, 1920)
    tmp = Path(path).with_suffix(".partial.mp4")
    cmd = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-nostdin",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1920x1080",
        "-r",
        "25",
        "-i",
        "-",
        "-vf",
        "fps=24,scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-tune",
        "grain",
        "-crf",
        "13",
        "-threads",
        "8",
        "-colorspace",
        "bt709",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-movflags",
        "+faststart",
        str(tmp),
    ]
    with sp.Popen(cmd, stdin=sp.PIPE) as p:
        yield p.stdin.write
        p.stdin.close()
        if p.wait():
            raise RuntimeError("Direct encode failed")
    tmp.replace(path)


def ramp(x, lo, hi):
    t = ((x - lo) / (hi - lo)).clamp(0, 1)
    return t * t * (3 - 2 * t)


class London(Finish):
    def configure(self, flags):
        self.flags = flags
        self.track = json.loads(Path("../london-e5-v21/track.json").read_text())[
            "track"
        ]
        if "D" in flags:
            self.coverage = np.load("coverage.npy", mmap_mode="r")
            assert self.coverage.shape == (COUNT, 198, 352)
        self.columns = torch.arange(self.shape[1], device=self.device)[None, None, :]

    def frame(self, src, mask, plate, normals, tiles, index, *args):
        self.frame_id = index
        if "P" in self.flags:
            if index == START:
                self.bracket = pier.seat(plate)
            plate = plate.copy()
            plate[pier.ROI] = self.bracket
        if "D" in self.flags:
            # Actual branch opacity over a continuous sky. Keep the building at left near.
            a = (
                torch.as_tensor(
                    self.coverage[index - START].copy(), device=self.device
                ).float()
                / 255
            )
            far = ramp(self.columns[:, :, :352] + 100, 177, 193)
            self.depth[:, :198, 100:452] = far * (1 - a)
        return super().frame(src, mask, plate, normals, tiles, index, *args)

    def finish_noise(self, noise, layer_alpha, x, y):
        if "A" not in self.flags:
            return noise
        gain = torch.full_like(noise[:1], GAIN)
        h, w = layer_alpha.shape[-2:]
        gain[:, y : y + h, x : x + w] -= (GAIN - 1) * layer_alpha
        return noise * gain

    def light(self, rgb, alpha, bg, *args):
        fg = super().light(rgb, alpha, bg, *args)
        if "B" not in self.flags:
            return fg
        # Neutralize excess rim chroma relative to the dark material under it.
        x, y, _ = self.track[center_index(self.frame_id, RATE) - FIRST]
        X = self.columns - x
        Y = self.rows * (self.shape[0] - 1) - y
        edge = (1 + torch.nn.functional.max_pool2d(-alpha, 23, 1, 11)) * alpha
        l = (fg * self.weights).sum(0, keepdim=True)
        head = 1 - ramp(Y, 335, 432)
        dark = 1 - ramp(l, 0.07, 0.23)
        rim = blur(edge, 5) * dark
        r, g, b = fg.split(1)
        excess = (b - 1.13 * g - 0.009 * (1 - head)).clamp_min(0)
        loss = torch.minimum(excess, 0.63 * b) * rim * (0.63 + 0.13 * head)
        fg = torch.cat([r + 0.11 * loss, g + 0.055 * loss, b - loss])
        # Very dim, local reflection, capped in linear light.
        # Invert the locked 85% placement before sampling reflected light.
        h, w = self.resize
        crop = bg[:, self.p.y : self.p.y + h, self.p.x : self.p.x + w]
        crop = torch.nn.functional.pad(
            crop, (0, w - crop.shape[2], 0, h - crop.shape[1]), mode="replicate"
        )
        nearby = torch.nn.functional.interpolate(
            blur(crop, 9)[None], self.shape, mode="bilinear", align_corners=False
        )[0]
        fg = fg + rim * 0.065 * (nearby - fg).clamp(-0.03, 0.03)

        def spot(cx, cy, rx, ry):
            d = ((X - cx) / rx) ** 2 + ((Y - cy) / ry) ** 2
            return 1 - ramp(d, 0.15, 1.0)

        skin = ramp(r - b, -0.015, 0.045)
        sheen = ramp(blur(l, 7), 0.35, 0.64) * (
            spot(196, 140, 87, 40) + spot(200, 243, 32, 36)
        )
        jaw = spot(202, 405, 83, 36) * (1 - ramp(l, 0.08, 0.22))
        cheek = spot(268, 267, 55, 43)
        fg = fg * torch.exp2(skin * (-0.21 * sheen + 0.18 * jaw + 0.10 * cheek))
        # Lift and diffuse only the blue badge immediately below the hands.
        badge = 1 - ramp(
            ((self.columns - 957) / 87) ** 2 + ((self.rows * 1079 - 839) / 70) ** 2,
            0.4,
            1,
        )
        badge = badge * ramp(b - r, 0.018, 0.062) * (1 - ramp(l, 0.06, 0.14))
        return fg + badge * (0.16 * fg + 0.17 * (blur(fg, 7) - fg).clamp(-0.025, 0.025))

    def focus_background(self, bg):
        if "C" not in self.flags:
            return super().focus_background(bg)
        plate, _ = self.plate(bg)
        ground = ramp(self.rows, 0.64, 0.86)
        # Dial back the extra relief in the foreground material.
        plate = torch.lerp(plate, bg, 0.52 * ground)
        far = self.depth
        # Two 3px box filters have combined variance 4/3. Mix to target
        # 0.8px on paving, 1px at facade and 1.2px at long distance.
        a = blur(plate)
        b = blur(a)
        near = torch.lerp(a, b, 0.50 * (1 - ground))
        near = torch.lerp(near, plate, 0.04 * ground)
        distant = torch.lerp(b, blur(b), 0.16)
        haze = far * (
            1 - ramp((distant * self.weights).sum(0, keepdim=True), 0.3, 0.65)
        )
        return torch.lerp(near, distant, far) + 0.025 * haze * (
            0.59 - distant
        ).clamp_min(0)


def render(name):
    flags = VARIANTS[name]
    prev = json.loads(Path("../london-e5-v21/V21.scene.json").read_text())
    assert COUNT == 375 and prev["profile"] == baseline()["profile"]
    assert digest("cache/audit.json") == prev["restoration"]["audit_sha256"]
    assert digest("../london-e5-v21/track.json") == digest("track-check.json")
    session = Session(BASE, "V19Mix", SOURCE, "cuda", start=START, finish_class=London)
    for k in (
        "profile",
        "plate_sha256",
        "depth_sha256",
        "detail",
        "analysis",
        "start",
        "plate_start",
    ):
        if session.audit[k] != prev[k]:
            raise ValueError(k)
    session.finish.source_filter = Treatment(
        "V21", json.loads(Path("cache/audit.json").read_text()), "cuda"
    )
    session.finish.configure(flags)
    if "D" in flags or "E" in flags:
        session.plate = Path(
            ("V22D" if name in ("V22Select", "V22Pier") else name) + "-plate.mp4"
        )
        session.audit["plate_sha256"] = digest(session.plate)
    session.audit.update(
        scene=name,
        restoration=prev["restoration"],
        trial={
            "flags": flags,
            "plate_gain": GAIN if "A" in flags else 1.0,
            "coverage": digest("coverage.npy") if "D" in flags else None,
        },
    )
    with session:
        session.render(
            Path(name + ".mp4"),
            START,
            START + COUNT,
            output_writer=direct if "A" in flags else writer,
        )
    Path(name + ".scene.json").write_text(json.dumps(session.audit, indent=2))


if __name__ == "__main__":
    render(sys.argv[1])
