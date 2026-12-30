"""Budapest V8. Isolated 1080p source-first still experiments on V7Mix70Angle."""

import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
import torch.nn.functional as F
from scene_render.finish import camera, linear
from seine_finish import gaussian, smooth
from treatment import SOURCE, START, Session, digest

from budapest_v7 import SeineControl, configure, selected
from korzo import lens_sigma
from motion_v7 import Mix70

TRIALS = {**{f"V8{i}": i for i in "ABCDE"}, "V8Mix": "ABCD"}


class BudapestV8(Mix70):
    trial = ""

    def refine_alpha(self, source, alpha):
        a = super().refine_alpha(source, alpha)
        if "A" not in self.trial:
            return a
        # Narrow only weak transitions. Preserve the half-coverage contour,
        # already-crisp edges, and the soft footprint of rapid sleeve motion.
        dx = F.pad(a[:, :, 2:] - a[:, :, :-2], (1, 1, 0, 0))
        dy = F.pad(a[:, 2:] - a[:, :-2], (0, 0, 1, 1))
        slope = gaussian(torch.hypot(dx, dy) / 2, 1.0)
        weak = 1 - smooth(slope, 0.095, 0.21)
        weight = self.sleeves() * weak * (1 - 0.68 * self.history.motion)
        return torch.lerp(a, smooth(a, 0.10, 0.90), weight * 0.82)

    def sky_return(self, fg, a, bg, s):
        # Add 50% of V7's broad sky return and a short, directional inner
        # wrap. No change in coverage or in the background outside alpha.
        sky = bg[:, :36, 335:515].mean((1, 2), keepdim=True)
        tint = (sky / sky.mean().clamp_min(0.01)).clamp(0.77, 1.26)
        silhouette = gaussian(a, 4)
        above = F.pad(silhouette[:, :-19], (0, 0, 19, 0), mode="replicate")
        top = (silhouette - above).clamp_min(0) * (1 - smooth(self.rows, 0.43, 0.53))
        cover = (s.hair + s.shoulder).clamp(0, 1) * (1 - s.skin)
        inside = gaussian(1 - a, 2.0)
        local = gaussian(camera(bg), 8, 2)
        extra = 6.5 * tint + 0.16 * inside * local * 255
        return linear((camera(fg) + top * cover * extra / 255).clamp(0, 1))

    def hand_focus(self, fg, a, s):
        # Lateral extension from the badge is a proxy for reaching forward,
        # not measured depth. Estimate each hand separately from skin mass.
        x = self.columns.float()
        hand = s.skin * smooth(self.rows, 0.54, 0.63) * a
        side = smooth(x, 904, 961)
        mass = torch.cat((hand * (1 - side), hand * side))
        reach = (mass * (x - 932).abs()).sum((1, 2)) / mass.sum((1, 2)).clamp_min(1)
        extension = smooth(reach, 120, 256)
        amount = torch.lerp(extension[0], extension[1], side)
        # Include neutral watch hardware close to the right hand, keeping
        # the badge and lanyard plane independent of any hand motion.
        nearby = F.max_pool2d(F.avg_pool2d(hand, 8, 8), 15, 1, 7)
        nearby = F.interpolate(
            nearby[None], size=a.shape[1:], mode="bilinear", align_corners=False
        )[0]
        watch = smooth(x, 1050, 1105) * (1 - smooth(x, 1240, 1310))
        watch = watch * smooth(nearby, 0.14, 0.65) * smooth(self.rows, 0.59, 0.70)
        support = torch.maximum(smooth(hand, 0.09, 0.54), watch)
        weight = gaussian(support, 3) * smooth(a, 0.75, 0.99)
        weight = self.history.stabilize("hand_focus", weight, 0.36, 0.12)
        # V7B's fixed pass is disabled in D. Interpolate two PSFs in
        # linear light, normalizing by coverage to exclude the stage.
        band = np.s_[:, 560:, :]
        detail = fg[band]
        rgba = torch.cat([detail * a[band], a[band]])

        def plane(distance):
            soft = gaussian(rgba, lens_sigma(distance))
            return soft[:3] / soft[3:].clamp_min(1e-5)

        soft = torch.lerp(plane(1.10), plane(1.01), amount)
        return torch.cat([fg[:, :560], torch.lerp(detail, soft, weight[band])], dim=1)

    def light(self, rgb, alpha, bg, normals, spill, original, surfaces):
        fg = super().light(rgb, alpha, bg, normals, spill, original, surfaces)
        if "B" in self.trial:
            fg = self.sky_return(fg, alpha, bg, surfaces)
        if "C" in self.trial:
            # Carry only the sweater to the final curve, excluding the
            # watch, badge and hands. Scene placement is 1:1, x=-10.
            body = smooth(self.rows, 0.40, 0.50)
            badge = (1 - smooth((self.columns.float() - 934).abs(), 87, 129)) * smooth(
                self.rows, 0.62, 0.73
            )
            cloth = alpha * body * (1 - surfaces.skin) * (1 - badge)
            cloth *= 1 - 0.9 * gaussian(surfaces.skin * body, 32, 8).clamp(0, 1)
            self.wool = F.pad(cloth[:, :, -self.p.x :], (0, -self.p.x))
        if "D" in self.trial:
            fg = self.hand_focus(fg, alpha, surfaces)
        return fg

    def expose_frame(self, composite, index):
        if "C" in self.trial:
            # After common tone mapping but before camera move and grain.
            # A smooth toe, no hard floor or global changes to the plate.
            out = camera(composite)
            y = (out * self.weights).sum(0, keepdim=True) * 255
            gain = 7.0 * (1 - smooth(y, 3, 29)) * self.wool
            composite = linear((out + gain / 255).clamp(0, 1))
        return super().expose_frame(composite, index)


def trial_finish(job, flags, depth):
    finish = BudapestV8(job.finish.p, job.shape, "cuda", depth)
    finish.trial = flags
    if "D" in flags:
        finish.choices = "ACD"
    return finish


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
    assert base["treatment"]["name"] == "V7Mix70Angle"
    assert base["treatment"]["hand_defocus"] == Mix70.hand_defocus
    for module in ("motion_v7.py", "budapest_v7.py", "seine_finish.py", "film.py"):
        assert digest(module) == base["source_assets"][module], module
    for file in ("aligned.npy", "skin.npy", "badge.npy"):
        assert digest(file) == base["source_assets"][file] == ref["source_assets"][file]
    assert digest("cache/audit.json") == ref["restoration"]["audit_sha256"]
    job = Session(
        Path("."), "Budapest", SOURCE, "cuda", start=START, finish_class=Mix70
    )
    control = Session(
        Path("."), "SeineF", SOURCE, "cuda", start=START, finish_class=SeineControl
    )
    for session, record in ((job, base), (control, ref)):
        for k in ("profile", "analysis", "detail", "depth_sha256", "plate_sha256"):
            assert session.audit[k] == record[k], k
    finishes = {
        "V7Mix70Angle": configure(job.finish, original),
        "SeineF": configure(control.finish, original),
    }
    depth = np.load("Budapest/defocus.npy")
    for key, flags in TRIALS.items():
        finish = trial_finish(job, flags, depth)
        finishes[key] = configure(finish, original)
    audit = {
        "frames": {},
        "trials": TRIALS,
        "profile": base["profile"],
        "source": base["analysis"]["source"],
        "plate": base["plate_sha256"],
        "code": {k: digest(k) for k in ("budapest_v8.py", "korzo_v8.py")},
    }
    previous = None
    for n, j, src, mask, plate, seine, save in selected(job):
        if previous != n:
            previous = n
            for f in finishes.values():
                f.env = None
        index = START + j
        if save:
            print("Still", n, "source", index, flush=True)
            audit["frames"][n] = {"index": index, "images": {}}
        iron = cv.imread(f"iron-{j}.png")[:, :, ::-1]
        assert np.array_equal(iron[:500], plate[:500])
        for key, f in finishes.items():
            bg = {"SeineF": seine, "V8E": iron}.get(key, plate)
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
