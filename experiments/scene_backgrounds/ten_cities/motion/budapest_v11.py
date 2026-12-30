"""E2 lighting controls and three still-only foreground alignment tests."""

import json
from dataclasses import asdict, replace
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from seine_finish import smooth
from treatment import SOURCE, START, Session, digest

from budapest_v7 import SeineControl, configure, selected
from budapest_v10 import plates
from interaction_v10 import Interaction
from korzo_v10 import LENSES
from korzo_v11 import ANGLES, geometry, receiver


class AlignmentFinish(Interaction):
    def configure_room(self):
        super().configure_room()
        # Lighting uses the live E2 projection of Parth, but its receiving
        # surface must match this angle rather than the original E2 plate.
        rail = torch.as_tensor(receiver(self.variant.optics), device=self.device)[None]
        self.rail = smooth(rail, 0.18, 0.98) * smooth(self.rows, 0.45, 0.51)


@torch.inference_mode()
def render():
    views = geometry()
    trials = {k: replace(Interaction.variant, optics=k) for k in ANGLES}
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
    assert base["treatment"]["name"] == "V10Mix-E2-Light"
    for file, sha in base["source_assets"].items():
        if file != "trial.txt":
            assert digest(file) == sha, file
    assert digest("cache/audit.json") == ref["restoration"]["audit_sha256"]
    backgrounds = plates(trials)
    job = Session(
        Path("."), "Budapest", SOURCE, "cuda", start=START, finish_class=Interaction
    )
    control = Session(
        Path("."), "SeineF", SOURCE, "cuda", start=START, finish_class=SeineControl
    )
    for session, record in ((job, base), (control, ref)):
        for k in ("profile", "analysis", "detail", "depth_sha256", "plate_sha256"):
            assert session.audit[k] == record[k], k
    finishes = {
        "V10Light": configure(job.finish, original),
        "SeineF": configure(control.finish, original),
    }
    depth = np.load("Budapest/defocus.npy")
    for key, trial in trials.items():
        f = AlignmentFinish(job.finish.p, job.shape, "cuda", depth)
        f.variant = trial
        finishes[key] = configure(f, original)
    audit = {
        "frames": {},
        "trials": {k: asdict(v) for k, v in trials.items()},
        "geometry": views,
        "control": base["treatment"],
        "lenses": {k: asdict(v) for k, v in LENSES.items()},
        "profile": base["profile"],
        "source": base["analysis"]["source"],
        "plate": base["plate_sha256"],
        "code": {k: digest(k) for k in ("budapest_v11.py", "korzo_v11.py")},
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
        if save:
            for candidate in backgrounds.values():
                assert np.array_equal(candidate[j][:397], plate[:397]), (
                    "Changed skyline"
                )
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
    render()
