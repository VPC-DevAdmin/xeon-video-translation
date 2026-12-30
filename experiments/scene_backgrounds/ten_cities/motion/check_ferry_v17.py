"""Plate-only tests using the registered Budapest sources, without a GPU."""

import json
from pathlib import Path

import numpy as np

from danube_v16 import BudapestV16
from danube_v17 import BudapestV17
from korzo_v11 import register


def measure(scene):
    # Re-render each moment with the same hull and unperturbed river.
    # V17 still refracts city lights in the control, even without the ferry.
    original = scene.boat_water

    def bypass(lights, wave, t):
        result = original(lights.copy(), wave.copy(), t)
        if isinstance(scene, BudapestV17):
            offset = scene.start_seconds
            scene.start_seconds = 90
            try:
                original(lights, wave, t)
            finally:
                scene.start_seconds = offset
        return result

    rows = []
    for n in range(96, 216, 6):
        scene.boat_water = original
        on = scene.draw(n)
        scene.boat_water = bypass
        off = scene.draw(n)
        diff = on[555:600, :800].astype("f") - off[555:600, :800]
        y = diff @ np.float32([0.21, 0.72, 0.07])
        x = round((scene.pos[0] + 25.7 * n / 24) * 1920 / 1672)
        # Signed brightness range of the bow crest and its trailing trough.
        bow = y[18:36, x + 331 : x + 395]
        wake = y[12:35, x - 81 : x + 12]
        rows.append((np.percentile(bow, 90) - np.percentile(bow, 10), wake.std()))
    scene.boat_water = original
    return dict(
        zip(
            ("bow_p90_minus_p10", "wake_contrast"),
            map(float, np.median(rows, 0)),
            strict=True,
        )
    )


if __name__ == "__main__":
    register()
    data = {}
    for cls in (BudapestV16, BudapestV17):
        scene = cls()
        data[cls.__name__] = measure(scene)
        print(data, flush=True)
        del scene
    Path("ferry-isolation.json").write_text(json.dumps(data, indent=2))
