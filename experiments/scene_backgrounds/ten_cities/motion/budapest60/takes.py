"""Wan 2.2 entry and forward section. Reuse the approved exit footage."""

import json
from pathlib import Path

root = "/work2/scenes/budapest60/"
base = json.loads(Path("../line2-departure-03/passC.json").read_text())
for name, first, last, frames, seed, detail in [
    (
        "enter",
        "empty-guide",
        "01-front",
        25,
        4751,
        "The front of the tram enters at speed from offscreen left moving right. Driver facing right, one warm headlamp. The right half is always empty.",
    ),
    (
        "head",
        "01-front",
        "02-broadside",
        69,
        67221,
        "The driver's cab on the right quickly passes out of the right edge of the image, followed by the moving windows and doors, the long middle carriage, then the black rubber accordion joint and pantograph. The tram fills the full width by the first second and continues passing rapidly to the right.",
    ),
    (
        "head2",
        "01-front",
        "02-broadside",
        57,
        98351,
        "Fast left to right pass. The front cab disappears completely off frame right. A row of yellow carriage doors and passenger windows continues sliding right at speed. A black accordion joint comes in from the left.",
    ),
    (
        "enter2",
        "empty-guide",
        "01-front",
        21,
        5459,
        "A yellow tram enters from the left, moving quickly rightward. The forward driving cab has one steady headlight and a lit destination sign. Heavy and purposeful. Empty track at right.",
    ),
]:
    prompt = (
        "Stationary locked tripod, real-time footage from Budapest at dusk, no camera movement. "
        + detail
        + " Long yellow and cream articulated electric tram already travelling briskly LEFT TO RIGHT at constant speed. Rigid structure. Wheels spin clockwise. Natural suspension motion, subtle reflections on moving glass, seated passengers. Static background, fixed rails. Natural shutter blur."
    )
    spec = dict(
        base,
        image=root + first + ".png",
        end_image=root + last + ".png",
        frames=frames,
        seed=seed,
        prompt=prompt,
    )
    Path(name + ".json").write_text(json.dumps(spec, indent=2))
