"""Decode every delivery frame and check the motion through each splice."""

import json
from pathlib import Path

import cv2 as cv
import numpy as np

streams = json.loads(Path("check.json").read_text())["streams"]
v, a, s = streams
assert (v["width"], v["height"], v["r_frame_rate"]) == (1920, 1080, "24/1")
assert a["tags"]["language"] == s["tags"]["language"] == "hun"
assert abs(float(v["duration"]) - float(a["duration"])) < 1 / 24
edits = [json.loads(Path(f"edit{i}.quality.json").read_text()) for i in range(5)]
assert sum(j["frames"] for j in edits) == 1218
assert all(not j["fallback_ranges"] and j["face_presence"] == 1 for j in edits)
cap = cv.VideoCapture("Parth-Budapest-26B-Hungarian.mp4")
diff = []
crops = []
key = [
    0,
    58,
    96,
    239,
    240,
    345,
    479,
    480,
    600,
    665,
    720,
    830,
    959,
    960,
    995,
    1100,
    1152,
    1168,
]
prev = None
i = 0
while True:
    ok, frame = cap.read()
    if not ok:
        break
    assert frame.shape == (1080, 1920, 3)
    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    assert gray.std() > 15
    if i:
        delta = cv.absdiff(prev, gray)
        diff.append(
            [delta.mean(), delta[270:424, 805:1045].mean(), delta[0:590, :540].mean()]
        )
    if i in key:
        crops.append(
            cv.resize(frame[80:440, 720:1120], (224, 202), interpolation=cv.INTER_AREA)
        )
    if i in (0, 240, 690, 1168):
        cv.imwrite(f"still-{i}.jpg", frame, [cv.IMWRITE_JPEG_QUALITY, 96])
    prev = gray
    i += 1
assert i == 1169
cv.imwrite(
    "faces.jpg",
    np.vstack([np.hstack(crops[j : j + 6]) for j in range(0, len(crops), 6)]),
)
d = np.array(diff)
assert d.min() > 0
report = dict(
    frames=i,
    median=np.median(d, axis=0).tolist(),
    p99=np.percentile(d, 99, axis=0).tolist(),
    peak=d.max(0).tolist(),
    peak_frames=(1 + d.argmax(0)).tolist(),
    splice_deltas={k: d[k - 1].tolist() for k in (240, 480, 720, 960)},
    levels=["full", "mouth_region", "city"],
)
Path("continuity.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report))
