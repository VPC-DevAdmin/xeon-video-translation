"""Render the locked V8Mix still treatment and log optical changes for review."""

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scene_render.finish import camera
from seine_finish import smooth
from treatment import COUNT, digest

from budapest_v8 import TRIALS, BudapestV8
from film import render
from korzo import lens_sigma


class MotionMix(BudapestV8):
    trial = TRIALS["V8Mix"]
    choices = "ACD"  # V8D replaces the fixed defocus from V7B.

    def configure_room(self):
        super().configure_room()
        self.focus_log = []

    def hand_focus(self, fg, a, s):
        out = super().hand_focus(fg, a, s)
        # Measure the exact applied V8D weights and optical residual without
        # feeding the diagnostics into the image or the stabilizer.
        x = self.columns.float()
        skin = s.skin * smooth(self.rows, 0.54, 0.63) * a
        side = smooth(x, 904, 961)
        hands = torch.cat((skin * (1 - side), skin * side))
        area = hands.sum((1, 2)).clamp_min(1)
        reach = (hands * (x - 932).abs()).sum((1, 2)) / area
        blend = smooth(reach, 120, 256)
        sigma2 = torch.lerp(
            reach.new_tensor(lens_sigma(1.10) ** 2),
            reach.new_tensor(lens_sigma(1.01) ** 2),
            blend,
        )
        support = self.history.saved["hand_focus"]
        delta = (camera(out) - camera(fg)).abs().mean(0, keepdim=True) * 255
        rms = ((hands * delta.square()).sum((1, 2)) / area).sqrt()
        strength = (hands * support).sum((1, 2)) / area
        probe = torch.cat([reach, blend, sigma2.sqrt(), strength, rms])
        maps = F.avg_pool2d(torch.cat([skin, support, delta])[:, 560:, 400:1440], 8)
        self.focus_log.append((probe.cpu().numpy(), maps.cpu().numpy()))
        return out


def main():
    ref = json.loads(Path("../cities-motion-07-angle/Budapest.scene.json").read_text())
    stills = json.loads(Path("../cities-motion-08/stills/manifest.json").read_text())
    assert ref["profile"]["scale"] == 1 and ref["profile"]["x"] == -10
    assert digest("Budapest/plate.mp4") == ref["plate_sha256"] == stills["plate"]
    assert digest("budapest_v8.py") == stills["code"]["budapest_v8.py"]
    assert not Path("Budapest.scene.json").is_symlink()
    for f in (
        "motion_v7.py",
        "budapest_v7.py",
        "seine_finish.py",
        "film.py",
        "track_camera.py",
        "korzo.py",
        "Korzo.png",
    ):
        assert digest(f) == ref["source_assets"][f], f
    log = []

    def factory(*args, **kwargs):
        instance = MotionMix(*args, **kwargs)
        log.append(instance)
        return instance

    render(
        "Budapest",
        finish_class=factory,
        extra_assets=(
            "motion_v8.py",
            "budapest_v8.py",
            "motion_v7.py",
            "budapest_v7.py",
            "seine_finish.py",
            "track_camera.py",
            "korzo.py",
            "Korzo.png",
        ),
        treatment={
            "name": "V8Mix",
            "trials": MotionMix.trial,
            "plate": "V7Mix70Angle",
            "hand_planes_m": [1.10, 1.01],
        },
    )
    samples = log[0].focus_log
    assert len(samples) == COUNT
    traces, maps = zip(*samples)
    np.savez_compressed(
        "focus.npz", traces=np.array(traces), maps=np.array(maps, dtype=np.float16)
    )
    print("complete", flush=True)


if __name__ == "__main__":
    main()
