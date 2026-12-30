"""Crop the locked fountain at native resolution for the XE7740 Wan runner."""

import json
import subprocess
from pathlib import Path

crop = (0, 396, 224, 592)
left, top, right, bottom = crop
subprocess.run(
    [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-i",
        "C07b.png",
        "-vf",
        f"crop={right - left}:{bottom - top}:{left}:{top}",
        "-frames:v",
        "1",
        "bowl.png",
    ],
    check=True,
)
for i, seed in enumerate([3707, 5722, 8108, 9142]):
    spec = {
        "image": "/work2/scenes/cities-motion-05/bowl.png",
        "native_xyxy": crop,
        "width": 512,
        "height": 448,
        "frames": 101,
        "fps": 24,
        "seed": seed,
        "steps": 40,
        "cfg": 3.5,
        "shift": 5.0,
        "prompt": (
            "Locked tripod close-up of a running London stone fountain at dusk. Real-time documentary footage. "
            "A compact steady white water plume rises continuously from the same nozzle, breaking naturally into soft spray at its crest. "
            "Water flows smoothly over the entire rim of the upper stone bowl and pours down in a continuous thin translucent curtain of vertical rivulets. "
            "Small drops accelerate downward and splash into the lower basin creating tiny ripples in the pool. "
            "Constant pump pressure, same plume height, still air, fixed lighting. The stone rims, pedestal, trees and monument remain perfectly stationary."
        ),
        "neg": "moving camera, camera shake, zoom, time lapse, slow motion, loop, surging jet, changing pressure, wind, change of water level, geyser, pulsing water, eruption, static water, flashing lights, rain, people, text, changing stone, morphing, cuts",
    }
    Path(f"bowl{i}.json").write_text(json.dumps(spec, indent=2))
