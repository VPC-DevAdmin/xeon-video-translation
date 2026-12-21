"""Stage London visual tests. A copies the exact V16Mix video during muxing."""

import json
from pathlib import Path

from v16 import MIX

CONTROLS = ["stable_materials", "shared_sensor", "stable_edges"]
VARIANTS = {
    "V17A": {},
    "V17B": {"stable_materials": 1},
    "V17C": {"shared_sensor": 1},
    "V17D": {"stable_edges": 1},
    "V17E": {},
    "V17Mix": {"stable_materials": 0.9, "shared_sensor": 0.78, "stable_edges": 0.85},
}
WEATHER = {"V17E", "V17Mix"}
SOUND = {"V17A", "V17Mix"}


def stage(root):
    base = json.loads((root / "base.json").read_text())
    if (
        base["scale"] != 0.85
        or any(base.get(k) for k in CONTROLS)
        or any(base.get(k) != v for k, v in MIX["V16Mix"].items())
    ):
        raise ValueError("Expected V16Mix")
    for name, changes in VARIANTS.items():
        if name == "V17A":
            continue
        directory = root / name
        directory.mkdir(exist_ok=True)
        for asset in ("plate.mp4", "defocus.npy"):
            relative = Path("../london_e5_source") / asset
            if name in WEATHER and asset == "plate.mp4":
                relative = Path("../continuity.mp4")
            target = directory / asset
            if not target.is_symlink():
                target.symlink_to(relative)
            if not target.samefile(directory / relative):
                raise ValueError(f"Wrong {asset} in {name}")
        (directory / "scene.json").write_text(json.dumps({**base, **changes}, indent=2))


if __name__ == "__main__":
    stage(Path.cwd())
