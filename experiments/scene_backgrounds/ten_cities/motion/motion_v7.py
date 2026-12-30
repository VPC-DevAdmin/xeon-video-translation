"""Render the optical V7 plate with the V7Mix presenter and a lighter hand pass."""

import argparse
from pathlib import Path

from budapest_v7 import TRIALS, BudapestFinish
from cities import build
from film import render
from korzo import Korzo


class Mix70(BudapestFinish):
    choices = TRIALS["V7Mix"]
    # Scale the extra linear-light blur contribution only, keeping V7B's
    # optical model, mask support and subject-independent defocus intact.
    hand_defocus = 0.70


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--perspective", action="store_true")
    args = parser.parse_args()
    if args.perspective:
        from track_camera import PerspectiveKorzo, track_vanishing_point

        plate = PerspectiveKorzo()
        assets = ("track_camera.py",)
        calibration = {"track_vp_1672": track_vanishing_point()}
    else:
        plate = Korzo(optical=True)
        assets = ()
        calibration = {}
    if Path("Budapest").is_symlink() or Path("Budapest.scene.json").is_symlink():
        raise RuntimeError("Use a separate motion workspace, not the still controls")
    build("Budapest", factory=lambda name, proof: plate)
    print("plate-ready", flush=True)
    render(
        "Budapest",
        finish_class=Mix70,
        extra_assets=(
            *assets,
            "motion_v7.py",
            "budapest_v7.py",
            "korzo.py",
            "Korzo.png",
            "seine_finish.py",
        ),
        treatment={
            "name": "V7Mix70Angle" if args.perspective else "V7Mix70",
            **calibration,
            "choices": Mix70.choices,
            "hand_defocus": Mix70.hand_defocus,
        },
    )
    print("complete", flush=True)


if __name__ == "__main__":
    main()
