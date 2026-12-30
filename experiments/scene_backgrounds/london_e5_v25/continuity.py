"""Compare motion-compensated cheek detail and show the badge gesture."""

import json
from pathlib import Path

import cv2 as cv
import numpy as np


def examine(path):
    cap = cv.VideoCapture(str(path))
    steps = []
    prior = last = None
    high = []
    strip = []
    for i in range(360):
        ok, frame = cap.read()
        assert ok
        if i in (133, 135, 136, 137, 140, 143):
            strip.append(frame[865:1023, 1250:1474])
        face = cv.cvtColor(frame[255:539, 1140:1500], cv.COLOR_BGR2GRAY)
        if not i:
            template = face[100:154, 115:259].copy()
        _, score, _, (x, y) = cv.minMaxLoc(
            cv.matchTemplate(face, template, cv.TM_CCOEFF_NORMED)
        )
        assert score > 0.6
        a = face[y + 36 : y + 119, x + 84 : x + 165].copy()
        band = a.astype("f") - cv.GaussianBlur(a.astype("f"), (0, 0), 1.15)
        if i:
            flow = cv.calcOpticalFlowFarneback(a, prior, None, 0.5, 3, 17, 3, 5, 1.1, 0)
            yy, xx = np.indices(a.shape, dtype="f")
            warped = cv.remap(
                last, xx + flow[:, :, 0], yy + flow[:, :, 1], cv.INTER_LINEAR
            )
            steps.append(np.mean(abs(warped - band)[36:54, 35:57]))
        high.append(band[36:54, 35:57].std())
        prior = a
        last = band
    cap.release()
    return {
        "detail": float(np.median(high)),
        "step": float(np.median(steps)),
        "p95": float(np.percentile(steps, 95)),
    }, np.hstack(strip)


if __name__ == "__main__":
    cv.setNumThreads(1)
    data = {}
    crops = []
    for f in ("../v24/V24Mix-Quiet-English.mp4", "V25-English.mp4"):
        stats, strip = examine(f)
        data[f] = stats
        crops.append(strip)
    cv.imwrite("badge.png", np.vstack(crops))
    Path("continuity.json").write_text(json.dumps(data, indent=2))
    print(data)
