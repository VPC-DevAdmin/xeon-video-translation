"""Render a selected V11 promenade angle using the approved lighting and sources."""

import json
import sys
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch
from treatment import COUNT, START, digest

from budapest_v11 import AlignmentFinish
from cities import build
from film import render
from korzo_v10 import LENSES, BudapestPlate
from korzo_v11 import geometry


def main(key):
    assert key in ("V11B", "V11C")
    root = Path("../cities-motion-11")
    base = json.loads((root / "Budapest.scene.json").read_text())
    still = json.loads((root / "stills/manifest.json").read_text())
    assert base["treatment"] == still["control"]
    assert base["treatment"]["name"] == "V10Mix-E2-Light"
    assert base["profile"] == still["profile"] and base["profile"]["scale"] == 1
    assert COUNT == 375 and START == base["start"]
    assert base["analysis"]["source"] == still["source"]
    for file, sha in (base["source_assets"] | still["code"]).items():
        if file != "trial.txt":
            assert digest(file) == sha, file
    assert Path("trial.txt").read_text().strip() == key
    assert not Path("Budapest").is_symlink()
    pose = geometry()[key]
    assert pose == still["geometry"][key]
    lens = asdict(LENSES[key])
    assert lens == still["lenses"][key]
    variant = replace(AlignmentFinish.variant, optics=key)
    assert asdict(variant) == still["trials"][key]
    jobs = []

    def factory(*args, **kwargs):
        job = AlignmentFinish(*args, **kwargs)
        job.variant = variant
        jobs.append(job)
        return job

    build("Budapest", factory=lambda name, proof: BudapestPlate(key))
    print("plate-ready", key, flush=True)
    render(
        "Budapest",
        finish_class=factory,
        extra_assets=("motion_v11.py", *still["code"], *base["source_assets"]),
        treatment={
            **base["treatment"],
            "name": key,
            "variant": asdict(variant),
            "placement": pose,
            "lens": lens,
        },
    )
    rows = torch.stack(jobs[0].audit_light).cpu().numpy()
    assert rows.shape == (COUNT, 3) and np.all(np.isfinite(rows)) and rows.min() > 0
    np.savetxt(
        "interaction.csv", rows, delimiter=",",
        header="visible_coverage,peak_shadow,peak_sky",
    )
    print("complete", key, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
