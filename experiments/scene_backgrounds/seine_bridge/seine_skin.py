"""Seine F. Reinforce only detail supported by the original English camera."""

import json
from pathlib import Path

import cv2 as cv
import numpy as np

# Within the 416-square native track. Stay away from the eyes and lower face.
ROI = np.s_[97:299, 88:325]
OFFSETS = (-4, -2, 2, 4)


def fine(g):
    return cv.GaussianBlur(g, (0, 0), 0.48) - cv.GaussianBlur(g, (0, 0), 1.48)


def supported(center, neighbors):
    """Average motion-aligned bands, rejecting motion, contours and sign changes."""
    yy, xx = np.indices(center.shape, dtype="f")
    l = center.astype("f")
    base = fine(l)
    total = base.copy()
    n = np.ones_like(base)
    trust = []
    for other in neighbors:
        flow = cv.calcOpticalFlowFarneback(
            center, other, None, 0.5, 3, 19, 3, 5, 1.1, 0
        )
        aligned = cv.remap(
            other.astype("f"),
            xx + flow[:, :, 0],
            yy + flow[:, :, 1],
            cv.INTER_CUBIC,
            borderMode=cv.BORDER_REFLECT,
        )
        texture = fine(aligned)
        mismatch = cv.GaussianBlur(abs(l - aligned), (0, 0), 1.8)
        w = 1 / (
            1
            + (mismatch / 5) ** 2
            + ((texture - base) / 4) ** 2
            + (np.linalg.norm(flow, axis=2) / 4) ** 2
        )
        w *= np.clip((texture * base - 0.015) / 0.24, 0, 1)
        total += w * texture
        n += w
        trust.append(w)
    both = np.minimum(np.maximum(*trust[:2]), np.maximum(*trust[2:]))
    detail = total / n
    # Bound the correction by the current sample. No transport of features
    # to a frame where the center pixel has no evidence for them.
    detail = np.sign(base) * np.minimum(
        abs(base), np.maximum(0, np.sign(base) * detail)
    )
    contrast = cv.GaussianBlur(base * base, (0, 0), 2.1)
    return 5 * np.tanh(1.22 * detail / 5) * both / (1 + (contrast / 18) ** 2)


def build():
    from crop import COUNT, FIRST, LENGTH, RATE, START, center_index, digest
    from restore import masks

    cv.setNumThreads(2)
    folder = Path("../london-e5-v21")
    track = json.loads((folder / "track.json").read_text())
    audit = json.loads(Path("cache/audit.json").read_text())
    assert digest(folder / "track.mkv") == track["sha256"] == audit["track"]
    assert track["first"] == FIRST and len(track["track"]) == LENGTH
    video = cv.VideoCapture(str(folder / "track.mkv"))
    seq = []
    for _ in range(LENGTH):
        ok, f = video.read()
        assert ok and f.shape == (416, 416, 3)
        seq.append(cv.cvtColor(f[ROI], cv.COLOR_BGR2GRAY))
    video.release()
    mask = masks()[1][ROI].copy()
    rows = np.arange(97, 299)[:, None]
    mask *= np.clip((rows - 237) / 8, 0, 1) + np.clip((169 - rows) / 10, 0, 1)
    mask *= np.clip((286 - rows) / 11, 0, 1)
    correction = []
    for i in range(START, START + COUNT):
        j = center_index(i, RATE) - FIRST
        signal = supported(seq[j], [seq[j + k] for k in OFFSETS])
        correction.append(signal * mask)
    change = np.stack(correction).astype("float32")
    assert np.isfinite(change).all() and abs(change).max() <= 5
    np.save("skin.npy", change)
    print(
        "Skin correction, 8-bit RMS",
        np.sqrt(np.mean(change[:, mask > 0.7] ** 2)),
        flush=True,
    )


if __name__ == "__main__":
    build()
