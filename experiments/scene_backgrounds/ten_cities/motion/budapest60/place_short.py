"""place_short.py: budapest60/place.py for a take shorter than the plate. The plate runs uncut from frame 0 and the picture ends with the take (FRAMES).
Only the length checks and the end fade differ from place.py; the locked scene files are read, never written."""
import os
FRAMES = int(os.environ.get("FRAMES", 1218))

import argparse
from fractions import Fraction
from tempfile import TemporaryDirectory
from scene_render.media import probe, size, writer
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from camera60 import Common, gaussian, smooth
from scene_render.finish import Finish, Profile
from scene_render.prepare import digest
from scene_render.session import Session


def verify(scene):
    if (
        digest(scene / "SHA256SUMS")
        != "62077a67da3d30a23bde6b222c7913c7949a93294401842ff90dcca9ce08c21d"
    ):
        raise ValueError("Expected the frozen Budapest 60 v1 manifest")
    required = {
        "scene.json",
        "plate.mp4",
        "rail.npy",
        "tram-light.csv",
        "crossing.json",
        "ambience.wav",
    }
    for line in (scene / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split()
        if name not in required or digest(scene / name) != expected:
            raise ValueError(f"Invalid Budapest asset: {name}")
        required.remove(name)
    if required:
        raise ValueError(f"Missing asset hashes: {required}")


class Budapest(Finish, Common):
    def attach(self, scene):
        if self.shape != (1080, 1920) or (self.p.scale, self.p.x, self.p.y) != (
            1,
            0,
            0,
        ):
            raise ValueError("Use a registered full HD take and the locked 1:1 profile")
        self.xx = torch.arange(1920, device=self.device)[None, None, :].float()
        self.yy = torch.arange(1080, device=self.device)[None, :, None].float()
        self.radius = ((self.xx - 959.5) / 1101) ** 2 + ((self.yy - 539.5) / 1101) ** 2
        cue = np.loadtxt(scene / "tram-light.csv", delimiter=",")
        if cue.shape != (1500, 5) or not np.array_equal(cue[:, 0], np.arange(1500)):
            raise ValueError("Incomplete cue sheet")
        self.cue = torch.as_tensor(cue[:, 2:], device=self.device, dtype=torch.float32)
        self.rail = (
            torch.as_tensor(
                np.load(scene / "rail.npy", allow_pickle=False), device=self.device
            )[None].float()
            / 255
        )
        self.ledge = smooth(self.yy + 0.029 * self.xx, 933, 962) * (
            1 - smooth(self.yy + 0.029 * self.xx, 1035, 1060)
        )

    def frame(
        self, src, mask, plate, normals, tiles, index, detail=None, reconstruction=None
    ):
        self.i = index
        return super().frame(
            src, mask, plate, normals, tiles, index, detail, reconstruction
        )

    def refine_alpha(self, source, alpha):
        # Preserve fractional hair. Limit feathering to existing transitions.
        feather = gaussian(alpha, 0.8)
        a = torch.lerp(
            alpha, feather, 0.44 + 0.32 * (1 - smooth(self.rows, 0.24, 0.36))
        )
        self.cover = gaussian(a, 38, 8)
        return a

    def light(self, rgb, alpha, bg, normals, spill, original, surfaces):
        fg = super().light(rgb, alpha, bg, normals, spill, original, surfaces)
        # A broad, direction-sensitive response confined to the silhouette.
        left, right, shade = self.cue[self.i]
        a = gaussian(alpha, 11, 2)
        side = (a.roll(-4, 2) - a.roll(4, 2)).mul(3).clamp(-1, 1)
        exposed = (1 - a).mul(2).clamp(0, 1) * alpha
        warm = fg.new_tensor([0.068, 0.037, 0.012])[:, None, None]
        return fg * (1 - 0.055 * exposed * shade) + warm * exposed * (
            left * side.relu() + right * (-side).relu()
        )

    def focus_background(self, bg):
        # Defocus, moving reflections and vehicle shadows are already baked.
        shade = F.pad(self.cover[:, :-12], (0, 0, 12, 0))
        return bg * (1 - shade * (0.075 * self.rail + 0.045 * self.ledge))

    def expose_frame(self, composite, index):
        return self.lens14(composite, index)

    def finish_noise(self, noise, layer_alpha, x, y):
        a = F.grid_sample(
            layer_alpha[None], self.grid, padding_mode="border", align_corners=False
        )[0]
        rng = torch.Generator(device=self.device).manual_seed(260000 + self.i)
        return noise * self.sensor + (1 - a) * torch.randn(
            a.shape, device=self.device, generator=rng
        )


def prepare_take(a, work):
    """Only source analysis is writable. Keep the 25 fps fallback private to this job."""
    info = probe(a.source)
    fps = Fraction(info["avg_frame_rate"])
    if (
        size(info) != (1080, 1920)
        or fps < 25
        or fps != Fraction(info["r_frame_rate"])
        or float(info.get("start_time", 0)) != 0
        or abs(float(info["duration"]) - FRAMES / 25) > 0.05
    ):
        raise ValueError("Supply zero-origin 1080p CFR, 60.00 s, 25 fps or higher")
    folder = a.root / "sources" / digest(a.source)
    if not folder.exists():
        if not (a.ben3 and a.david):
            raise ValueError("First use requires --ben3 and --david")
        from scene_render.analysis import matte, geometry
        from scene_render.prepare import prepare

        alpha = work / "alpha.mkv"
        normals = work / "geometry.npz"
        matte(a.source, a.ben3, alpha, a.device)
        geometry(a.source, alpha, a.david, normals, a.provider)
        prepare(a.root, a.source, alpha, normals)
    if fps > 25:
        if not (folder / "detail").exists():
            from scene_render.temporal import prepare_detail

            prepare_detail(a.root, a.source)
        return a.root
    # Native 25 fps does not contain extra temporal samples to recover.
    scene = a.root / "budapest-60"
    dest = work / scene.name
    dest.mkdir()
    (work / "sources").symlink_to(
        (a.root / "sources").resolve(), target_is_directory=True
    )
    (dest / "plate.mp4").symlink_to((scene / "plate.mp4").resolve())
    profile = json.loads((scene / "scene.json").read_text())
    profile.update(temporal_detail=0, supported_texture=0)
    (dest / "scene.json").write_text(json.dumps(profile))
    return work


def faded_writer(path, shape, watermark=None, *, fine=False):
    # The shared writer accepts an optional final FFmpeg filter chain.
    filters = f"fade=t=in:s=0:n=8,fade=t=out:s={FRAMES - 9}:n=8"
    return writer(path, shape, filters, fine=fine)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--source", type=Path)
    parser.add_argument("--edit", type=Path, action="append", default=[])
    parser.add_argument("--out", type=Path)
    parser.add_argument("--ben3", type=Path)
    parser.add_argument("--david", type=Path)
    parser.add_argument("--provider", default="CPUExecutionProvider")
    parser.add_argument("--fade", action="store_true")
    parser.add_argument("--check", action="store_true")
    a = parser.parse_args()
    scene = a.root / "budapest-60"
    verify(scene)
    if a.check:
        # Exercise all new hooks at full resolution without a person or a job.
        profile = Profile(**json.loads((scene / "scene.json").read_text()))
        f = Budapest(profile, (1080, 1920), a.device)
        f.attach(scene)
        rgb = np.zeros((1080, 1920, 3), "uint8")
        mask = rgb[:, :, :1].copy()
        geom = np.zeros((128, 128, 3), "f")
        for i in (385, 386):
            out = f.frame(
                rgb,
                mask,
                rgb + 96,
                (420, geom),
                [],
                i,
                np.zeros(mask.shape[:2], "int8"),
            )
            assert out.shape == rgb.shape and out.mean() > 60
        print("Verified the Budapest asset hashes and empty-matte finish.")
        return
    if not a.source or not a.out:
        parser.error("Provide --source and --out")
    if a.out.exists() or a.out.resolve().is_relative_to(scene.resolve()):
        parser.error("Choose a new output outside the locked scene")
    with (
        TemporaryDirectory(dir=a.root) as scratch,
        Session(
            prepare_take(a, Path(scratch)),
            "budapest-60",
            a.source,
            a.device,
            finish_class=Budapest,
        ) as job,
    ):
        job.finish.attach(scene)
        if job.total != FRAMES:
            raise ValueError(f"Supply exactly {FRAMES} prepared frames")
        job.render(
            a.out,
            0,
            FRAMES,
            edits=a.edit,
            output_writer=faded_writer if a.fade else writer,
        )
        job.audit["end_fade_frames"] = 8 if a.fade else 0
        job.audit["scene_manifest_sha256"] = digest(scene / "SHA256SUMS")
        a.out.with_suffix(".scene.json").write_text(json.dumps(job.audit, indent=2))


if __name__ == "__main__":
    main()
