"""Prepare two independent, short, native-cadence Wan actions per location."""

import json
import sys
from pathlib import Path

import cv2 as cv

dest = Path(sys.argv[1])
dest.mkdir(exist_ok=True, parents=True)
for k, source, rect, shape, action in [
    (
        "vltava",
        "02",
        (128, 159, 544, 263),
        (896, 224),
        "Fast river current continuously pours over a long low weir, churning white foam below the straight crest. Small surface ripples break up amber vertical reflections on both sides of the weir. Immobile old stone bridge and piers.",
    ),
    (
        "danube",
        "03b",
        (224, 207, 608, 303),
        (896, 224),
        "Rippling blue Danube river in a steady breeze, short irregular wavelets flow from left to right and continuously break the reflected golden lights into scattered shimmering streaks. The distant quay, stone bridge piers, railing and buildings stay absolutely still.",
    ),
    (
        "square",
        "07b",
        (0, 157, 155, 312),
        (480, 480),
        "Steady fountain jet spouts up and cascades down, flowing vigorously over the rim in a thin curtain of falling water. Spray splashes and ripples travel across the pool. Stationary stone fountain, background, architecture, trees and statues.",
    ),
]:
    src = cv.imread(str(Path(__file__).resolve().parents[1] / f"C{source}.png"))
    x, y, r, b = rect
    assert cv.imwrite(str(dest / f"{k}.png"), src[y * 2 : b * 2, x * 2 : r * 2])
    for i in range(2):
        spec = {
            "seed": 1147 + 135 * i,
            "frames": 81,
            "fps": 24,
            "steps": 40,
            "cfg": 3.5,
            "shift": 5.0,
            "width": shape[0],
            "height": shape[1],
            "image": f"/work2/scenes/cities-motion-01/{k}.png",
            "rect": rect,
            "prompt": "Static locked tripod. Real-time documentary recording at blue hour. "
            + action
            + " No camera motion. Natural speed, steady lighting.",
            "neg": "panning, camera shake, zoom, time lapse, still water, still photograph, flicker, pulsing exposure, giant waves, flood, rain, change of weather, new objects, boat, person, bird, text, deformation, cuts, animation",
        }
        (dest / f"{k}{i}.json").write_text(json.dumps(spec, indent=2))
