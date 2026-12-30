"""Isolated treatments applied to the immutable V18 A+B calibration."""

import json
from pathlib import Path

VARIANTS = {
    "V19A": {"face_light": 1.0},
    "V19B": {"supported_texture": 1.0},
    "V19C": {"cloth_depth": 1.0},
    "V19Mix": {"face_light": 0.9, "supported_texture": 1.0, "cloth_depth": 0.8},
}


def profile(base, name):
    knobs = dict.fromkeys(VARIANTS["V19Mix"], 0.0)
    if base["scale"] != 0.85 or any(base.get(k) for k in knobs):
        raise ValueError("Expected V18 A+B at 85%")
    return {**base, **knobs, **VARIANTS[name]}


if __name__ == "__main__":
    old = Path("../london-e5-v18")
    baseline = json.loads((old / "V18AB.scene.json").read_text())
    if baseline["scene"] != "V18AB" or baseline["start"] != 437:
        raise ValueError("Wrong source window")
    for name in VARIANTS:
        folder = Path(name)
        folder.mkdir(exist_ok=True)
        for asset in ("plate.mp4", "defocus.npy"):
            dst = folder / asset
            target = old / "V18AB" / asset
            if not dst.is_symlink():
                dst.symlink_to(Path("..") / target)
            if not dst.samefile(target):
                raise ValueError(f"Wrong {dst}")
        (folder / "scene.json").write_text(
            json.dumps(profile(baseline["profile"], name), indent=2)
        )
    if not Path("sources").is_symlink():
        Path("sources").symlink_to(old / "sources")
