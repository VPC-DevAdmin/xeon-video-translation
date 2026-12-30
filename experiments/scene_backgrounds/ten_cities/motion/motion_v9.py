"""Budapest V9. A/B/C unchanged, 60% of the V7Mix70-to-V8D focus change."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from seine_finish import gaussian, smooth
from treatment import COUNT, digest

from budapest_v8 import TRIALS, BudapestV8
from cities import build
from film import render
from korzo import lens_sigma
from korzo_v9 import FocusKorzo


class FocusMix(BudapestV8):
    trial = TRIALS["V8Mix"]
    choices = "ACD"
    fraction = 0.60

    def configure_room(self):
        super().configure_room()
        self.metrics = []

    def hand_focus(self, fg, a, s):
        # Evaluate both paths on the *same* linear input. V8D replaced
        # V7's defocus, so scaling the V8 output alone loses the V7 base.
        variable = super().hand_focus(fg, a, s)
        # Frozen V7Mix70 mask, shared with the original source calibration.
        hands = s.skin * smooth(self.rows, 0.55, 0.65) * a
        lower = hands[:, 580:, :]
        region = F.avg_pool2d(lower, 8, 8, ceil_mode=True)
        wrist = smooth(self.columns.float(), 1070, 1140) * (
            1 - smooth(self.columns.float(), 1210, 1260)
        )

        def expand(size):
            pooled = F.max_pool2d(region, size, 1, size // 2)
            return F.interpolate(
                pooled[None], lower.shape[1:], mode="bilinear", align_corners=False
            )[0]

        weight = smooth(torch.maximum(expand(5), expand(19) * wrist), 0.13, 0.78)
        weight = gaussian(weight, 5) * a[:, 580:, :]
        detail = fg[:, 580:, :]
        fixed = torch.cat(
            [
                fg[:, :580],
                torch.lerp(
                    detail,
                    gaussian(detail, lens_sigma(1.10)),
                    weight * self.hand_defocus,
                ),
            ],
            dim=1,
        )
        result = torch.lerp(fixed, variable, self.fraction)
        # Check the actual change from the baseline for every source frame.
        change = (variable - fixed).abs().sum()
        actual = (result - fixed).abs().sum()
        self.metrics.append(torch.stack([change, actual]))
        return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--continuous-focus", action="store_true")
    revised = parser.parse_args().continuous_focus
    plate = FocusKorzo
    if revised:
        from korzo_v9b import ContinuousKorzo

        plate = ContinuousKorzo

    previous = json.loads(
        Path("../cities-motion-08-mix/Budapest.scene.json").read_text()
    )
    assert previous["profile"]["scale"] == 1 and previous["profile"]["x"] == -10
    assert FocusMix.hand_defocus == 0.70
    for file in (
        "motion_v7.py",
        "budapest_v7.py",
        "budapest_v8.py",
        "seine_finish.py",
        "film.py",
        "track_camera.py",
        "korzo.py",
        "Korzo.png",
        "C03b.png",
        "danube0-a.mp4",
        "danube1-a.mp4",
    ):
        assert digest(file) == previous["source_assets"][file], file
    for path in (
        "Budapest",
        "Budapest/plate.mp4",
        "Budapest/defocus.npy",
        "Budapest.scene.json",
    ):
        if Path(path).is_symlink():
            raise RuntimeError("Use an isolated output directory")
    build("Budapest", factory=lambda name, proof: plate())
    print("plate-ready", flush=True)
    jobs = []

    def factory(*args, **kwargs):
        job = FocusMix(*args, **kwargs)
        jobs.append(job)
        return job

    render(
        "Budapest",
        finish_class=factory,
        extra_assets=(
            "motion_v9.py",
            "korzo_v9.py",
            *(("korzo_v9b.py",) if revised else ()),
            "budapest_v8.py",
            "motion_v7.py",
            "budapest_v7.py",
            "seine_finish.py",
            "track_camera.py",
            "korzo.py",
            "Korzo.png",
        ),
        treatment={
            "name": "V9b" if revised else "V9",
            "focus_base": "V7Mix70Angle",
            "V8D_fraction": FocusMix.fraction,
            "boat_sigma_native": plate.hull_sigma,
        },
    )
    changes = torch.stack(jobs[0].metrics).cpu().numpy()
    assert len(changes) == COUNT and np.allclose(
        changes[:, 1], changes[:, 0] * FocusMix.fraction, rtol=1e-4
    )
    np.savetxt("focus.csv", changes, delimiter=",", header="V8D_delta,V9_delta")
    print("complete", flush=True)


if __name__ == "__main__":
    main()
