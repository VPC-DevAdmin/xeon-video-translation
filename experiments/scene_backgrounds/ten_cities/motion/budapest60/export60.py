"""Deliver an unwarped 25 Hz clean background and a separate finished view."""

import json
from pathlib import Path
import subprocess as sp
import numpy as np
import torch
from scene_render.finish import camera, linear, Profile
from scene_render import coherence, optics
from camera60 import Common

PROFILE = Path("../cities-motion-NearTram-B-wan26B/Budapest/scene.json")
H, W = 1080, 1920


def encoder(name, master):
    return sp.Popen(
        [
            "ffmpeg",
            "-nostdin",
            "-loglevel",
            "error",
            "-y",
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
            "-an",
            "-filter_threads",
            "4",
            "-vf",
            "scale=out_color_matrix=bt709:out_range=tv,format="
            + ("yuv444p" if master else "yuv420p"),
            "-c:v",
            "libx264",
            "-threads",
            "18",
            "-preset",
            "fast",
            "-crf",
            "10" if master else "14",
            "-colorspace",
            "bt709",
            "-color_trc",
            "bt709",
            "-color_primaries",
            "bt709",
            "-metadata",
            "title=Budapest - Line 2 - "
            + ("Clean plate" if master else "Viewing copy"),
            "-movflags",
            "+faststart",
            name,
        ],
        stdin=sp.PIPE,
    )


class Lens:
    def __init__(self, p):
        self.p = p
        self.weights = torch.tensor([0.2126, 0.7152, 0.0722], device="cuda")[
            :, None, None
        ]
        self.xx = torch.arange(W, device="cuda")[None, None, :].float()
        self.yy = torch.arange(H, device="cuda")[None, :, None].float()
        self.radius = ((self.xx - 959.5) / 1101) ** 2 + ((self.yy - 539.5) / 1101) ** 2

    def view(self, rgb, i):
        p = self.p
        bg = linear(torch.as_tensor(rgb, device="cuda").permute(2, 0, 1).float() / 255)
        luma = (bg * self.weights).sum(0, keepdim=True).clamp_min(0.0001)
        bg *= 1 + (p.contrast - 1) * (luma - 0.18) / (luma + 0.18) * (1 - luma)
        bg = optics.photographic(bg, self.weights, p.camera_finish)
        bg = coherence.camera_response(bg, self.weights, p.shared_sensor)
        out = camera(Common.lens14(self, bg, i)) * 255
        gen = torch.Generator(device="cuda").manual_seed(7919 + i)
        val = (out * self.weights).sum(0, keepdim=True) / 255
        amp = p.grain * (1 + p.camera_finish * (3.6 * val * (1 - val) - 0.32))
        raw = torch.randn((1, H, W), device="cuda", generator=gen) * amp
        noise = coherence.sensor_noise(
            out, self.weights, p.grain, p.shared_sensor, gen.manual_seed(7919 + i)
        )
        out += self.sensor * torch.lerp(raw, noise, p.shared_sensor)
        out += 1.0 * torch.randn(
            (1, H, W), device="cuda", generator=gen.manual_seed(260000 + i)
        )
        return (
            out.round().clamp(0, 255).byte().permute(1, 2, 0).contiguous().cpu().numpy()
        )


@torch.inference_mode()
def render():
    assert Path("city.done").exists()
    profile = json.loads(PROFILE.read_text())
    profile.update(
        x=0,
        y=0,
        navy_detail=0.0,
        fabric_top=0.0,
        focus=0.0,
        plate_detail=0.0,
        optical_match=0.0,
    )
    Path("scene.json").write_text(json.dumps(profile, indent=2))
    lens = Lens(Profile(**profile))
    city = np.memmap("city.rgb", "u1", "r", shape=(1500, H, W, 3))
    span = json.loads(Path("crossing.json").read_text())
    first, last = span["start_frame"], span["end_exclusive"]
    assert first == 310 and 310 < last < 600
    tram = np.memmap("pass.rgb", "u1", "r", shape=(last - first, H, W, 3))
    overhead = np.load("overhead.npy")
    with encoder("plate.mp4", True) as raw, encoder("view.mp4", False) as view:
        for i in range(1500):
            if first <= i < last:
                f = tram[i - first].copy()
            else:
                f = city[i].copy()
                sky = f[:128]
                sky[:] = np.rint(sky + overhead * (np.float32([36, 39, 44]) - sky))
            raw.stdin.write(memoryview(f))
            view.stdin.write(memoryview(lens.view(f, i)))
            if i % 150 == 0:
                print(i)
    assert raw.returncode == view.returncode == 0
    print("ready")


if __name__ == "__main__":
    render()
