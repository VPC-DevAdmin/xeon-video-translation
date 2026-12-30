"""Check the delivered files in the current directory. No speaker involved."""

import cv2 as cv
import numpy as np
import json
from pathlib import Path

Path("work").mkdir(exist_ok=True)
spec = json.loads(Path("crossing.json").read_text())
assert spec["start_frame"] == 310 and spec["end_exclusive"] == 479
field = np.loadtxt("tram-light.csv", delimiter=",")
assert field.shape == (1500, 5) and np.isfinite(field).all()
assert np.array_equal(field[:, 0], np.arange(1500)) and np.array_equal(
    field[:, 1], field[:, 0] / 25
)
assert field[:290, 2:].max() == field[500:, 2:].max() == 0 and field[:, 4].max() > 0.99
print("peak L/R/shade", field[:, 2:].max(0))
for name in ("plate.mp4", "Budapest-60s.mp4"):
    v = cv.VideoCapture(name)
    assert [v.get(k) for k in (3, 4, 5, 7)] == [1920, 1080, 25, 1500]
    diffs = []
    strip = []
    last = None
    for i in range(1500):
        ok, f = v.read()
        assert ok
        if i in (309, 310, 311, 478, 479, 480):
            strip.append(f[600:880, :200] if i <= 311 else f[600:880, -200:])
        if i in (60, 325, 391, 455, 867, 1499):
            cv.imwrite(
                "work/" + name + str(i) + ".jpg",
                cv.resize(f, (600, 338), interpolation=cv.INTER_AREA),
            )
        if last is not None:
            delta = cv.absdiff(f, last)
            diffs.append([delta.mean(), delta[540:585, 245:615].mean()])
        last = f
    assert not v.read()[0]
    d = np.array(diffs)
    outside = np.r_[d[:309], d[479:]]
    print(
        name,
        "min/max difference",
        d.min(0),
        d.max(0),
        "max off passage",
        outside.max(0),
        "water by 10s",
        [round(np.mean(t[:, 1]), 2) for t in np.array_split(d, 6)],
    )
    cv.imwrite(
        "work/" + name + "edge.png",
        np.vstack([np.hstack(strip[:3]), np.hstack(strip[3:])]),
    )
    assert d.min() > 0 and outside[:, 0].max() < 6
