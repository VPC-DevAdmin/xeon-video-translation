"""Stage three cumulative E5 profiles with the exact V13 plate and lens map."""

import json
import sys
from pathlib import Path


def stage(root):
    base = root / "london_e5_source"
    profile = json.loads((base / "scene.json").read_text())
    for version, option in zip(
        ("V14A", "V14B", "V14C"), ("daylight_balance", "navy_detail", "plate_detail")
    ):
        profile[option] = 1.0
        if option == "navy_detail":
            profile["fabric_top"] = 0.385
        folder = root / version
        folder.mkdir(exist_ok=True)
        for name in ("plate.mp4", "defocus.npy"):
            dest = folder / name
            if not dest.is_symlink():
                dest.symlink_to(Path("..") / base.name / name)
            if not dest.samefile(base / name):
                raise ValueError(f"Unexpected {version} {name}")
        (folder / "scene.json").write_text(json.dumps(profile, indent=2) + "\n")


if __name__ == "__main__":
    stage(Path(sys.argv[1]))
