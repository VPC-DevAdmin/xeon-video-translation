"""Independent first/last-frame Wan 2.2 jobs for the Line 2 departure."""

import json
from pathlib import Path

ROOT = "/work2/scenes/line2-departure-01/"
SIDE, TAIL, CLEAR = "02-broadside.png", "03-rear.png", "empty-guide.png"
BASE = """Locked tripod, real time street documentary at blue hour on Budapest's Pest embankment. Fixed background and stationary camera. A close old yellow and cream articulated electric tram is already rolling briskly from LEFT TO RIGHT along straight tracks at constant speed, filmed across its side. The entire tram translates steadily RIGHT. Steel wheels rolling clockwise on rails. Heavy carriage with tiny natural suspension vibrations, rigid doors and window frames, subtle changing reflections in the glass, passengers in winter coats carried along with the tram, steady fluorescent interior. The rails, pavement and castle remain stationary. Natural shutter blur."""
END = """ The last carriage passes. The empty rear driving cab faces left and travels to the RIGHT, two small red tail lamps glowing steadily. The tram uncovers the Danube and iron fence progressively from left to right."""
NEG = """tracking camera, panning, zoom, cuts, time lapse, frozen vehicle, backwards movement, reversing, stopped tram, opening doors, second tram, morphing, deforming windows, floating, bouncing, flicker, pedestrians, cars, boats, exposure changes, animated illustration, cartoon, subtitles, text overlay"""
jobs = [
    (
        "passA",
        SIDE,
        TAIL,
        97,
        99461,
        BASE + END + " Still travelling to the right at the last frame.",
    ),
    (
        "passB",
        SIDE,
        TAIL,
        81,
        8931,
        "Static camera. A yellow tram passes quickly across the entire shot to the right. Its doors and windows enter from the left edge and slide past the camera to the right. The rear of the tram comes into view at left and continues to the right. Its steel wheels roll continuously. No stop. Natural passengers, warm carriage lights. Stationary cityscape and curb.",
    ),
    ("passC", SIDE, TAIL, 65, 67221, BASE + END),
    (
        "exitA",
        TAIL,
        CLEAR,
        33,
        58841,
        BASE
        + END
        + " The tail of the tram clears the right edge completely, leaving empty tracks.",
    ),
    (
        "exitB",
        TAIL,
        CLEAR,
        41,
        72341,
        "Locked camera. The rear of the yellow tram continues smoothly to the right and quickly disappears entirely offscreen right, wheels rolling, revealing empty tracks, iron fence and river. No camera movement.",
    ),
    (
        "exitC",
        TAIL,
        CLEAR,
        25,
        180661,
        "Locked tripod. Short exposure. The last section of a departing tram is already in steady rightward motion. Its two red rear markers, windscreen and doors move evenly toward the RIGHT edge and disappear from view. Steel wheels roll on the rails. Empty tracks remain. Consistent focus and exposure.",
    ),
    (
        "exitD",
        TAIL,
        CLEAR,
        21,
        47019,
        "In real time, the tram slowly recedes to the right out of frame. Stationary camera. View across the side of a tram with clear red tail lamps leaving the picture to the right. Gradually uncovers the river from left to right, constant speed, sharp shutter, realistic street documentary.",
    ),
    (
        "long",
        SIDE,
        CLEAR,
        121,
        51349,
        BASE
        + END
        + " The tram fully exits at the right edge. The last second shows empty rails and the river.",
    ),
]
if __name__ == "__main__":
    for key, start, end, n, seed, prompt in jobs:
        spec = {
            "image": ROOT + start,
            "end_image": ROOT + end,
            "width": 832,
            "height": 480,
            "frames": n,
            "fps": 24,
            "steps": 40,
            "cfg": 3.5,
            "shift": 5.0,
            "seed": seed,
            "prompt": prompt,
            "neg": NEG,
        }
        Path(key + ".json").write_text(json.dumps(spec, indent=2))
