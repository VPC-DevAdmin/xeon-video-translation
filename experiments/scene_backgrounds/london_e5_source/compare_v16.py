"""Check V16 against V15Mix and render a six-way grid or a two-way close-up."""

import argparse
from pathlib import Path

from compare_v15 import PATCHES, REGIONS, verify
from motion_v15 import encode
from v16 import CONTROLS, MIX, VARIANTS

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mix", action="store_true", help="Review V16Mix only")
    mix = parser.parse_args().mix
    variants = MIX if mix else VARIANTS
    base = Path("../v15/V15Mix")
    PATCHES["shoulder"] = (1124, 568)
    REGIONS.update(shoulder=(1124, 565, 1194, 624), crown=(1300, 260, 1355, 284))
    verify(list(variants), base=base, controls=CONTROLS, variants=variants)
    names = (
        ["Baseline", "Combined"]
        if mix
        else [
            "Baseline",
            "Sky light",
            "Shadows",
            "Reconstruction",
            "Optics",
            "Calibration",
        ]
    )
    labels = dict(zip([base.name, *variants], names, strict=True))
    output = "V16Mix-pair.mp4" if mix else "V16-motion.mp4"
    encode(output, list(labels), labels=labels, baseline=base)
