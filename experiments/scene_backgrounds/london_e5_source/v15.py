"""Stage independent London treatments and the selected blend from the V14C profile."""

import json
from pathlib import Path

CONTROLS = [
    "bicubic",
    "temporal_detail",
    "local_contrast",
    "material_light",
    "camera_finish",
]
VARIANTS = {"V15" + suffix: {key: 1.0} for suffix, key in zip("ABCDE", CONTROLS)}
VARIANTS["V15Mix"] = dict(zip(CONTROLS, [1, 0.52, 0.8, 0.35, 0.33]))


def stage(root):
    base = json.loads((root / "base.json").read_text())
    if base["scale"] != 0.85 or any(base.get(k) for k in CONTROLS):
        raise ValueError("Expected unmodified V14C")
    stage_profiles(root, base, VARIANTS)


def stage_profiles(root, base, variants):
    for name, changes in variants.items():
        folder = root / name
        folder.mkdir(exist_ok=True)
        for key in ("plate.mp4", "defocus.npy"):
            path = folder / key
            if not path.is_symlink():
                path.symlink_to(Path("../london_e5_source") / key)
            if path.resolve(strict=True) != (root / "london_e5_source" / key).resolve(
                strict=True
            ):
                raise ValueError("Incorrect plate or depth")
        (folder / "scene.json").write_text(json.dumps({**base, **changes}, indent=2))


if __name__ == "__main__":
    stage(Path.cwd())
