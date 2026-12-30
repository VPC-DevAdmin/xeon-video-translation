"""Matched Budapest focus and staging trials. No motion output."""

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from scene_render.finish import camera
from seine_finish import gaussian, smooth
from treatment import SOURCE, START, Session, digest

from budapest_v7 import SeineControl, configure, selected
from korzo import FRAMES, source_offset
from korzo_camera import PLACEMENTS
from korzo_v10 import LENSES, BudapestPlate
from motion_v9 import FocusMix


@dataclass(frozen=True)
class Trial:
    optics: str
    native_hands: bool = False
    edge: float = 0.0


TRIALS = {
    "V10A": Trial("A"),
    "V10B": Trial("B"),
    "V10C": Trial("A", native_hands=True),
    "V10D": Trial("A", edge=1.0),
    "V10E": Trial("E3"),
    "V10Mix": Trial("A", native_hands=True, edge=1.0),
}


class BudapestV10(FocusMix):
    variant = Trial("A")

    def hand_focus(self, fg, a, s):
        if self.variant.native_hands:
            # Bypass both the fixed and reach-dependent V9b passes.
            return fg
        return super().hand_focus(fg, a, s)

    def refine_alpha(self, source, alpha):
        a = super().refine_alpha(source, alpha)
        strength = self.variant.edge
        if strength:
            # Undo part of the two stacked sleeve contrast curves. Avoid
            # evaluating the parent a second time (it owns temporal state).
            w = 0.46 * self.sleeves() * (1 - self.history.motion)
            loose = torch.lerp(a, a + (a - smooth(a, 0.10, 0.90)), w)
            a = torch.lerp(a, gaussian(loose, 0.8), strength)
        return a

    def expose_frame(self, composite, index):
        if self.variant.edge:
            # Scatter only bright, warm practicals after occlusion. The
            # mask is in final frame coordinates before camera and grain.
            rgb = camera(composite)
            lamp = smooth(rgb[:1], 0.76, 0.94) * smooth(rgb[:1] - rgb[2:], 0.06, 0.22)
            luminous = lamp * composite
            glow = 0.70 * gaussian(luminous, 4) + 0.30 * gaussian(luminous, 12, 3)
            composite = (
                composite + (glow - luminous) * (0.095 * self.variant.edge)
            ).clamp_min(0)
        return super().expose_frame(composite, index)


def plates(trials):
    # Same 24 Hz action, 25 Hz source and three history frames as V8.
    ticks = {
        j
        for n in FRAMES
        for j in range(max(0, source_offset(n) - 3), source_offset(n) + 1)
    }
    result = {}
    for key in {trial.optics for trial in trials.values()}:
        print("Plate", key, flush=True)
        scene = BudapestPlate(key)
        result[key] = {j: scene.draw((2 * j + 1) * 24 // 50) for j in sorted(ticks)}
        del scene
    return result


@torch.inference_mode()
def render(trials=TRIALS):
    cv.setNumThreads(3)
    out = Path("stills")
    out.mkdir(exist_ok=True)
    base = json.loads(Path("Budapest.scene.json").read_text())
    ref = json.loads(Path("../seine-bridge-01/SeineF.scene.json").read_text())
    original = json.loads(Path("../london-e5-v25/V25.scene.json").read_text())[
        "profile"
    ]
    assert base["profile"] == dict(ref["profile"], x=-10)
    assert base["profile"]["scale"] == 1 and base["start"] == ref["start"] == START
    assert base["treatment"]["name"] == "V9b"
    for file, sha in base["source_assets"].items():
        if file != "trial.txt":
            assert digest(file) == sha, file
    assert digest("cache/audit.json") == ref["restoration"]["audit_sha256"]
    backgrounds = plates(trials)
    job = Session(
        Path("."), "Budapest", SOURCE, "cuda", start=START, finish_class=FocusMix
    )
    control = Session(
        Path("."), "SeineF", SOURCE, "cuda", start=START, finish_class=SeineControl
    )
    for session, record in ((job, base), (control, ref)):
        for k in ("profile", "analysis", "detail", "depth_sha256", "plate_sha256"):
            assert session.audit[k] == record[k], k
    finishes = {
        "V9b": configure(job.finish, original),
        "SeineF": configure(control.finish, original),
    }
    depth = np.load("Budapest/defocus.npy")
    for key, trial in trials.items():
        f = BudapestV10(job.finish.p, job.shape, "cuda", depth)
        f.variant = trial
        finishes[key] = configure(f, original)
    audit = {
        "frames": {},
        "trials": {k: asdict(v) for k, v in trials.items()},
        "placements": {k: asdict(v) for k, v in PLACEMENTS.items()},
        "lenses": {k: asdict(v) for k, v in LENSES.items()},
        "profile": base["profile"],
        "source": base["analysis"]["source"],
        "plate": base["plate_sha256"],
        "code": {
            k: digest(k) for k in ("budapest_v10.py", "korzo_v10.py", "korzo_camera.py")
        },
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
        for key, f in finishes.items():
            bg = (
                backgrounds[trials[key].optics][j]
                if key in trials
                else (seine if key == "SeineF" else plate)
            )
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--reframe", action="store_true")
    if parser.parse_args().reframe:
        render({"V10A": TRIALS["V10A"], **{"V10" + k: Trial(k) for k in PLACEMENTS}})
    else:
        render()
