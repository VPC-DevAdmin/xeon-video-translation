"""Matched still trials. Run in the isolated XE7740 worker via seventh.sh."""

import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
import torch.nn.functional as F
from presenter import SilverRiverside
from scene_render.finish import camera, linear
from scene_render.media import reader
from seine_finish import SkinFinish, gaussian, smooth
from treatment import SOURCE, START, Session, digest

from film import CityFinish
from korzo import FRAMES, lens_sigma, source_offset

TRIALS = {"V7A": "A", "V7B": "AB", "V7C": "AC", "V7D": "AD", "V7Mix": "ABCD"}


class SeineControl(SkinFinish, SilverRiverside):
    pass


class BudapestFinish(CityFinish):
    choices = "A"
    hand_defocus = 1.0

    def sleeves(self):
        off_center = smooth((self.columns.float() - 930).abs(), 210, 285)
        return (
            off_center
            * smooth(self.rows, 0.45, 0.56)
            * (1 - smooth(self.rows, 0.86, 0.94))
        )

    def wrap_strength(self):
        if "D" not in self.choices:
            return super().wrap_strength()
        return 0.30 - 0.17 * self.sleeves()

    def refine_alpha(self, source, alpha):
        a = super().refine_alpha(source, alpha)
        if "D" in self.choices:
            # Steepen only fractional coverage, without another erosion.
            a = a + 0.34 * self.sleeves() * (a - smooth(a, 0.12, 0.88)) * (-1)
        return a

    def light(self, rgb, alpha, bg, normals, spill, original, surfaces):
        fg = super().light(rgb, alpha, bg, normals, spill, original, surfaces)
        if "C" in self.choices:
            # Broad sky return only where the silhouette opens upward.
            # Sample empty sky at upper left. Keep skin and branding intact.
            sky = bg[:, :36, 335:515].mean((1, 2), keepdim=True)
            tint = (sky / sky.mean().clamp_min(0.01)).clamp(0.77, 1.26)
            silhouette = gaussian(alpha, 4)
            above = F.pad(silhouette[:, :-19], (0, 0, 19, 0), mode="replicate")
            top = (silhouette - above).clamp_min(0) * (
                1 - smooth(self.rows, 0.43, 0.53)
            )
            material = (surfaces.hair + surfaces.shoulder).clamp(0, 1)
            out = camera(fg)
            dark = 1 - smooth((out * self.weights).sum(0, keepdim=True), 0.075, 0.23)
            lift = 4.8 * dark * surfaces.cloth
            fill = 13 * top * material
            out = out + (1 - surfaces.skin) * (lift + tint * fill) / 255
            fg = linear(out.clamp(0, 1))
        if "B" in self.choices:
            # Estimate the front hand plane from warm skin coverage. Include
            # the adjoining watch but keep the badge and torso in focus.
            hands = surfaces.skin * smooth(self.rows, 0.55, 0.65) * alpha
            lower = hands[:, 580:, :]
            region = F.avg_pool2d(lower, 8, 8, ceil_mode=True)
            near = F.max_pool2d(region, 5, 1, 2)
            reach = F.max_pool2d(region, 19, 1, 9)
            wrist = smooth(self.columns.float(), 1070, 1140) * (
                1 - smooth(self.columns.float(), 1210, 1260)
            )

            def full(mask):
                return F.interpolate(
                    mask[None], lower.shape[1:], mode="bilinear", align_corners=False
                )[0]

            weight = smooth(torch.maximum(full(near), full(reach) * wrist), 0.13, 0.78)
            weight = gaussian(weight, 5) * alpha[:, 580:, :]
            # A 20 cm offset from the eyes accounts for the chest sitting
            # behind the focus plane. Operate on linear colour before grain.
            detail = fg[:, 580:, :]
            soft = gaussian(detail, lens_sigma(1.10))
            fg = torch.cat(
                [fg[:, :580], torch.lerp(detail, soft, weight * self.hand_defocus)],
                dim=1,
            )
        return fg


def configure(finish, original):
    finish.configure_room()
    finish.card = finish.card.astype("f")
    for j, axis in enumerate(("x", "y")):
        finish.card[:, j] = (finish.card[:, j] - original[axis]) / original["scale"]
    return finish


def selected(job):
    # Only decode input material. Three preceding source samples support
    # temporal matte and colour history at each requested instant.
    targets = {source_offset(n): n for n in FRAMES}
    with job, reader("SeineF/plate.mp4") as seine:
        for j in range(max(targets) + 1):
            src, mask, plate, control = job.src(), job.mask(), job.bg(), seine()
            if any(f is None for f in (src, mask, plate, control)):
                raise ValueError("Truncated still input")
            for offset, n in targets.items():
                if 0 <= offset - j <= 3:
                    yield n, j, src, mask, plate, control, j == offset


@torch.inference_mode()
def render():
    cv.setNumThreads(2)
    out = Path("stills")
    out.mkdir(exist_ok=True)
    base = json.loads(Path("Budapest.scene.json").read_text())
    ref = json.loads(Path("../seine-bridge-01/SeineF.scene.json").read_text())
    original = json.loads(Path("../london-e5-v25/V25.scene.json").read_text())[
        "profile"
    ]
    assert base["profile"] == dict(ref["profile"], x=-10)
    assert base["profile"]["scale"] == 1 and base["start"] == ref["start"] == START
    for file in ("aligned.npy", "skin.npy", "badge.npy"):
        assert digest(file) == base["source_assets"][file] == ref["source_assets"][file]
    assert digest("cache/audit.json") == ref["restoration"]["audit_sha256"]
    job = Session(
        Path("."), "Budapest", SOURCE, "cuda", start=START, finish_class=CityFinish
    )
    control = Session(
        Path("."), "SeineF", SOURCE, "cuda", start=START, finish_class=SeineControl
    )
    for session, record in ((job, base), (control, ref)):
        for k in ("profile", "analysis", "detail", "depth_sha256", "plate_sha256"):
            assert session.audit[k] == record[k], k
    finishes = {
        "V6D6": configure(job.finish, original),
        "SeineF": configure(control.finish, original),
    }
    depth = np.load("Budapest/defocus.npy")
    for key, flags in TRIALS.items():
        finish = BudapestFinish(job.finish.p, job.shape, "cuda", depth)
        finish.choices = flags
        finishes[key] = configure(finish, original)
    audit = {
        "frames": {},
        "trials": TRIALS,
        "profile": base["profile"],
        "source": base["analysis"]["source"],
    }
    previous = None
    for n, j, src, mask, plate, seine, save in selected(job):
        if previous != n:
            previous = n
            backgrounds = [
                cv.imread(f"plate-{k}-{n}.png")[:, :, ::-1].copy() for k in (0, 1)
            ]
            for f in finishes.values():
                f.env = None
        index = START + j
        if save:
            print("Still", n, "source", index, flush=True)
            audit["frames"][n] = {"index": index, "images": {}}
        for key, f in finishes.items():
            if key == "V6D6":
                bg = plate
            elif key == "SeineF":
                bg = seine
            else:
                bg = backgrounds[int("B" in f.choices)]
            frame = f.frame(
                src.copy(),
                mask.copy(),
                bg.copy(),
                (job.x0, job.normals[index]),
                [],
                index,
                job.detail[index],
                None,
            )
            if save:
                path = out / f"{key}-{n}.png"
                if not cv.imwrite(str(path), frame[:, :, ::-1]):
                    raise OSError(path)
                audit["frames"][n]["images"][key] = digest(path)
    (out / "manifest.json").write_text(json.dumps(audit, indent=2))


if __name__ == "__main__":
    render()
