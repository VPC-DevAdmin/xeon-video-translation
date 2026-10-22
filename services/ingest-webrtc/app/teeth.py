"""Tone down rendered teeth: FlashHead draws them evenly bright white, which reads as cartoonish.

Teeth are found as bright, nearly colourless pixels next to lip-pink ones in the lower
middle of the frame (nose and cheek highlights border orange skin, not pink lips), then
darkened slightly towards ivory under a feathered mask. Numpy only; about 2 ms on a
512x512 frame with an open mouth, and an early exit when nothing qualifies."""
import os

import numpy as np

GAIN = float(os.getenv("ASSISTANT_TEETH_GAIN", "0.88"))     # 1 disables
WARM = np.array((6, 2, -8), np.float32)                      # towards ivory


def _box_blur(mask: np.ndarray, radius: int) -> np.ndarray:
    k = 2 * radius + 1
    p = np.pad(mask, radius, mode="edge").cumsum(0).cumsum(1)
    p = np.pad(p, ((1, 0), (1, 0)))
    return (p[k:, k:] - p[:-k, k:] - p[k:, :-k] + p[:-k, :-k]) / (k * k)


def tone(frame: np.ndarray, gain: float = GAIN) -> np.ndarray:
    """The frame with its teeth toned, or the same frame object when there are none."""
    if gain >= 1:
        return frame
    h, w = frame.shape[:2]
    y0, y1, x0, x1 = 3 * h // 8, 3 * h // 4, w // 4, 3 * w // 4
    roi = frame[y0:y1, x0:x1]
    mx, mn = roi.max(2), roi.min(2)
    candidate = (mx > 150) & ((mx - mn) < 0.32 * mx)
    if not candidate.any():
        return frame
    roi = roi.astype(np.float32)
    mx, mn = mx.astype(np.float32), mn.astype(np.float32)
    s = (mx - mn) / np.maximum(mx, 1)
    mask = np.clip((mx - 150) / 40, 0, 1) * np.clip((0.32 - s) / 0.12, 0, 1)
    r, g, b = roi[..., 0], roi[..., 1], roi[..., 2]
    lips = ((r - g > 45) & (b > g - 4) & (mx > 110)).astype(np.float32)   # pink, not orange skin
    mask *= _box_blur(lips, 6) > 0.04
    if not mask.any():
        return frame
    mask = np.clip(_box_blur(mask, 2) * 1.3, 0, 1)[..., None]
    out = frame.copy()
    out[y0:y1, x0:x1] = np.clip(roi + (roi * gain + WARM - roi) * mask, 0, 255).astype(np.uint8)
    return out
