"""Use only the checked native 60 Hz V21 texture signal on the right cheek."""

import hashlib
import json
from pathlib import Path

import cv2 as cv
import numpy as np
from crop import COUNT, FIRST, LENGTH, RATE, START, center_index, digest
from restore import masks, texture

ROI = np.s_[204:320, 198:334]
V21 = Path("../london-e5-v21")


def support():
    skin = masks()[1][ROI].copy()
    skin[:28] = 0
    skin[82:, :69] = 0
    return skin


def average(window):
    gray, fine = window[2]
    yy, xx = np.indices(gray.shape, dtype="f")
    total = fine.copy()
    weights = np.ones_like(total)
    for j, (other, delta) in enumerate(window):
        if j == 2:
            continue
        flow = cv.calcOpticalFlowFarneback(gray, other, None, 0.5, 3, 17, 3, 5, 1.1, 0)
        x, y = xx + flow[:, :, 0], yy + flow[:, :, 1]
        aligned = cv.remap(delta, x, y, cv.INTER_LINEAR)
        offset = cv.remap(other, x, y, cv.INTER_LINEAR).astype("f") - gray
        mismatch = cv.GaussianBlur(abs(offset), (0, 0), 1.75)
        w = 1 / (1 + (mismatch / 7) ** 2 + ((aligned - fine) / 9) ** 2)
        total += w * aligned
        weights += w
    return total / weights


def build():
    audit = json.loads(Path("cache/audit.json").read_text())
    assert digest(V21 / "track.mkv") == audit["track"]
    files = sorted((V21 / "restored").rglob("*.png"))
    assert len(files) == LENGTH
    cv.setNumThreads(2)
    video = cv.VideoCapture(str(V21 / "track.mkv"))
    sha = hashlib.sha256()
    frames = []
    for path in files:
        ok, original = video.read()
        assert ok
        restored = cv.imread(str(path))
        sha.update(restored)
        layer = cv.resize(restored, (416, 416), interpolation=cv.INTER_AREA)
        delta = texture(original[:, :, ::-1], layer[:, :, ::-1])
        frames.append(
            (cv.cvtColor(original, cv.COLOR_BGR2GRAY)[ROI].copy(), delta[ROI].copy())
        )
    video.release()
    assert sha.hexdigest() == audit["restored_sha256"]
    result = []
    for i in range(START, START + COUNT):
        j = center_index(i, RATE) - FIRST
        # Five native samples spanning two analysis ticks either side.
        # Align both the original fine signal and 80% of the restoration.
        # Reinsert the averaged fine band over the unmodified center base.
        window = []
        for offset in (-5, -2, 0, 2, 5):
            gray, delta = frames[j + offset]
            l = gray.astype("f")
            high = l - cv.GaussianBlur(l, (0, 0), 1.3)
            if offset == 0:
                center = high
            window.append((gray, high + 0.80 * delta))
        result.append(average(window) - center)
    np.save("aligned.npy", np.stack(result))
    print(
        "verified native frames",
        len(frames),
        "averaged patches",
        len(result),
        flush=True,
    )


if __name__ == "__main__":
    build()
