"""Stage the five E5 experiments or their selected mix on top of V15Mix."""

import argparse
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
# Both A and E lower forehead highlights. Split the correction between them.
MIX = {
    "V16Mix": {
        "sky_light": 0.72,
        "material_shadows": 0.75,
        "reconstruction": 0.0,
        "optical_match": 1.0,
        "shot_calibration": 0.28,
    }
}


def stage(root, *, mix=False):
    base = json.loads((root / "base.json").read_text())
    if (
        base["scale"] != 0.85
        or any(base.get(k) for k in CONTROLS)
        or any(base.get(k) != v for k, v in PREVIOUS["V15Mix"].items())
    ):
        raise ValueError("Expected the selected V15Mix at 85%")
    stage_profiles(root, base, MIX if mix else VARIANTS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mix", action="store_true", help="Stage only V16Mix")
    stage(Path.cwd(), mix=parser.parse_args().mix)
