"""Run five independent E5 experiments using the selected V15Mix settings."""

import json
from pathlib import Path

from v15 import VARIANTS as PREVIOUS
from v15 import stage_profiles

CONTROLS = [
    "sky_light",
    "material_shadows",
    "reconstruction",
    "optical_match",
    "shot_calibration",
]
VARIANTS = {"V16" + suffix: {key: 1.0} for suffix, key in zip("ABCDE", CONTROLS)}


def stage(root):
    base = json.loads((root / "base.json").read_text())
    if (
        base["scale"] != 0.85
        or any(base.get(k) for k in CONTROLS)
        or any(base.get(k) != v for k, v in PREVIOUS["V15Mix"].items())
    ):
        raise ValueError("Expected the selected V15Mix at 85%")
    stage_profiles(root, base, VARIANTS)


if __name__ == "__main__":
    stage(Path.cwd())
