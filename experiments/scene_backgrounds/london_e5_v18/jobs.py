"""Stage independent 24 Hz actions from a single London rock pigeon pose."""

import json
from pathlib import Path

import cv2 as cv
import numpy as np

dest = Path("v18/wan")
remote = "/work2/scenes/london-e5-v18/"
dest.mkdir(parents=True, exist_ok=True)
cap = cv.VideoCapture("v18/anchor.mp4")
cap.set(cv.CAP_PROP_POS_FRAMES, 36)
ok, upright = cap.read()
assert ok and upright.shape == (720, 1280, 3)
cap.release()
base = json.loads(Path("v7/wan/p5.json").read_text())
base.pop("end_image")
base.update(steps=40, fps=24)
base["neg"] += "，头部消失，头部变形，脖子伸长，身体变形，额外四肢，重影，模糊"


def pose(name, width, height, x, y, zoom):
    # Ground reference is x=298, y=432 in the 1280 wide feed and upright frames.
    m = np.float32([[zoom, 0, x - 298 * zoom], [0, zoom, y - 432 * zoom]])
    frame = cv.warpAffine(
        upright, m, (width, height), flags=cv.INTER_LANCZOS4, borderValue=(0, 255, 0)
    )
    assert cv.imwrite(str(dest / (name + ".png")), frame)
    return name, width, height


stand = pose("stand", 704, 448, 330, 366, 1.14)
left = pose("left", 1408, 416, 224, 355, 1.14)
right = pose("right", 1408, 416, 1187, 355, 1.14)
launch = pose("launch", 992, 800, 391, 609, 0.86)


def job(name, seed, length, start, end, action):
    assert length % 4 == 1
    spec = dict(
        base,
        seed=seed,
        frames=length,
        width=start[1],
        height=start[2],
        image=remote + start[0] + ".png",
        prompt=action
        + " A single real London rock pigeon in right-facing side profile, round slate head, visible red eye, dark short beak, compact iridescent neck, two charcoal wing bars. Full bird in frame, same apparent size. Detailed high shutter speed wildlife footage, bright uniform chroma green cyclorama and green floor.",
    )
    if end:
        spec["end_image"] = remote + end[0] + ".png"
    (dest / (name + ".json")).write_text(json.dumps(spec, indent=2))


for i, seed in enumerate([527, 1819, 2173, 3461]):
    job(
        f"fly{i}",
        seed,
        49,
        launch,
        None,
        "The pigeon immediately pushes off with both feet and flies steeply diagonally up and right, repeated powerful flapping wing strokes, feet tuck up. Tracking camera follows and keeps the entire airborne pigeon centered with space above the wings. Continuous side view of takeoff and sustained vigorous flight.",
    )
for i, seed in enumerate([197, 859]):
    job(
        f"walk{i}",
        seed,
        65,
        left,
        right,
        "Upright pigeon walks briskly right on level ground in six alternating steps. Head stays high above the chest and level, small forward head bobs with each step. Both wings folded. Fixed camera.",
    )
    job(
        f"look{i}",
        seed + 31,
        49,
        stand,
        stand,
        "Pigeon stands upright on planted feet, watches the ground, tilts its head slightly to listen, then looks forward. Gentle breathing and blinking. Static camera.",
    )
for i, seed in enumerate([331, 921, 1415, 2951]):
    action = "pecks once at a seed" if i % 2 == 0 else "makes two quick pecks at a seed"
    job(
        f"feed{i}",
        seed,
        49,
        stand,
        stand,
        f"Pigeon tips its whole body forward, bends its legs slightly and {action} on the green ground, bill touches the floor, then stands upright. Feet stay planted. Clear profile throughout. Fixed camera.",
    )

# Endpoint-constrained take if the freely tracked launches leave the stage.
# The final pose comes from the original London pigeon reference still.
wing = cv.imread("v5/wan/air.png")[:500, :580]
start = pose("launch_small", 800, 640, 301, 524, 0.69)
m = np.float32([[1.42, 0, 55], [0, 1.42, -75]])
end = cv.warpAffine(
    wing, m, (800, 640), flags=cv.INTER_LANCZOS4, borderValue=(0, 255, 0)
)
assert cv.imwrite(str(dest / "aloft.png"), end)
job(
    "fly4",
    6723,
    49,
    start,
    ("aloft", 800, 640),
    "A pigeon instantly leaps into vigorous flight, first pushes off from both toes and immediately makes many rapid wing beats, flying steadily right. Tracking camera follows so the pigeon stays centered in side view, in midair with legs tucked. Strong repeated upstrokes and downstrokes.",
)
