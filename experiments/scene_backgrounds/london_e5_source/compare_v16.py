"""Check the five V16 deltas against V15Mix, then render the matched motion grid."""

from pathlib import Path

from compare_v15 import PATCHES, REGIONS, verify
from motion_v15 import encode
from v16 import CONTROLS, VARIANTS

if __name__ == "__main__":
    base = Path("../v15/V15Mix")
    PATCHES["shoulder"] = (1124, 568)
    REGIONS.update(shoulder=(1124, 565, 1194, 624), crown=(1300, 260, 1355, 284))
    verify(list(VARIANTS), base=base, controls=CONTROLS, variants=VARIANTS)
    names = [
        "Baseline",
        "Sky light",
        "Shadows",
        "Reconstruction",
        "Optics",
        "Calibration",
    ]
    labels = dict(zip([base.name, *VARIANTS], names))
    encode("V16-motion.mp4", list(labels), labels=labels, baseline=base)
