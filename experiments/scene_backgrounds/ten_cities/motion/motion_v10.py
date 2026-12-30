"""Original-English Budapest V10Mix at the approved E2 camera position."""

import json
from dataclasses import asdict, replace
from pathlib import Path

from treatment import COUNT, START, digest

from budapest_v10 import TRIALS, BudapestV10
from cities import build
from film import render
from korzo_camera import PLACEMENTS
from korzo_v10 import LENSES, BudapestPlate


class E2Mix(BudapestV10):
    variant = replace(TRIALS["V10Mix"], optics="E2")


def main():
    base = json.loads(Path("../cities-motion-09b/Budapest.scene.json").read_text())
    still = json.loads(Path("../cities-motion-10e2/stills/manifest.json").read_text())
    profile = base["profile"]
    assert COUNT == 375 and START == base["start"]
    assert profile == still["profile"] and profile["scale"] == 1
    assert base["analysis"]["source"] == still["source"]
    variant = E2Mix.variant
    optics = LENSES[variant.optics]
    placement = PLACEMENTS[optics.close]
    assert asdict(optics) == still["lenses"]["E2"]
    assert asdict(placement) == still["placements"]["E2"]
    assert variant.native_hands and variant.edge == 1
    for key, sha in (base["source_assets"] | still["code"]).items():
        if key != "trial.txt":
            assert digest(key) == sha, key
    for file in ("Budapest", "Budapest.scene.json", "Budapest.mp4"):
        if Path(file).is_symlink():
            raise RuntimeError("Use a separate motion directory")
    build("Budapest", factory=lambda name, proof: BudapestPlate(variant.optics))
    print("plate-ready", flush=True)
    render(
        "Budapest",
        finish_class=E2Mix,
        extra_assets=(
            "motion_v10.py",
            *still["code"],
            "motion_v9.py",
            "budapest_v8.py",
            "motion_v7.py",
            "budapest_v7.py",
            "seine_finish.py",
            "track_camera.py",
            "korzo.py",
            "korzo_v9.py",
            "korzo_v9b.py",
            "Korzo.png",
        ),
        treatment={
            "name": "V10Mix-E2",
            "variant": asdict(variant),
            "placement": asdict(placement),
            "lens": asdict(optics),
        },
    )
    print("complete", flush=True)


if __name__ == "__main__":
    main()
