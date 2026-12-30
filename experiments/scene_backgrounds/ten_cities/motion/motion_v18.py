"""V18 ferry test with V11C as the sole presenter light source."""

import json
import sys
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch
from scene_render.finish import linear
from scene_render.media import reader
from treatment import COUNT, START, digest

from budapest_v11 import AlignmentFinish
from cities import build
from danube_v14 import GrainMatch
from danube_v18 import JOINT, BudapestV18
from film import render
from korzo_v11 import geometry
from wan_ferry import ASSETS


def main(key):
    root = Path("../cities-motion-11C")
    base = json.loads((root / "Budapest.scene.json").read_text())
    baseline = root / "Budapest/plate.mp4"
    parent = json.loads(Path("../cities-motion-17/Budapest.scene.json").read_text())
    assert parent["treatment"]["name"] == "V17"
    assert parent["treatment"]["presenter_plate"] == base["plate_sha256"]
    assert key == "V18" and Path("trial.txt").read_text().strip() == key
    assert base["treatment"]["name"] == "V11C" and base["profile"]["scale"] == 1
    assert COUNT == 375 and base["start"] == START
    assert digest(baseline) == base["plate_sha256"]
    assert geometry()["V11C"] == base["treatment"]["placement"]
    for file, sha in parent["source_assets"].items():
        if file != "trial.txt":
            assert digest(file) == sha, file
    assert not Path("Budapest").is_symlink()
    build("Budapest", factory=lambda name, proof: BudapestV18())
    print("plate-ready", key, flush=True)
    jobs = []

    class LockedFinish(GrainMatch, AlignmentFinish):
        variant = replace(AlignmentFinish.variant, optics="V11C")

        def light(self, rgb, alpha, bg, *args):
            plate = control()
            assert plate is not None
            return super().light(rgb, alpha, linear(self.tensor(plate)), *args)

    def factory(*args, **kwargs):
        job = LockedFinish(*args, **kwargs)
        jobs.append(job)
        return job

    assert asdict(LockedFinish.variant) == base["treatment"]["variant"]
    with reader(baseline) as control:
        render(
            "Budapest",
            finish_class=factory,
            extra_assets=(
                "motion_v18.py",
                "danube_v18.py",
                "wan_ferry.py",
                "prepare_v18.py",
                "generate_v18.sh",
                *ASSETS,
                *parent["source_assets"],
            ),
            treatment={
                **parent["treatment"],
                "name": key,
                "joint_ferry": JOINT,
                "presenter_plate": base["plate_sha256"],
            },
        )
    rows = torch.stack(jobs[0].audit_light).cpu().numpy()
    expected = np.loadtxt(root / "interaction.csv", delimiter=",")
    assert rows.shape == (COUNT, 3) and np.allclose(rows, expected, rtol=1e-5)
    np.savetxt(
        "interaction.csv",
        rows,
        delimiter=",",
        header="visible_coverage,peak_shadow,peak_sky",
    )
    print("complete", key, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
