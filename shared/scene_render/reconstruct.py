"""Robust native-grid luma reconstruction from subpixel capture displacements."""

import cv2
import numpy as np


def reconstruct(frames):
    """One regularized back-projection step using the four neighboring observations.

    Start from the center capture, model a small optical blur, project to each
    neighbor's sampling positions and return the supported high-band residual.
    Output is a signed correction in 1/16 code units, never a replacement frame.
    """
    h, w = frames[2].shape
    dim = (max(48, w // 3), max(48, h // 3))
    small = [cv2.resize(f, dim, interpolation=cv2.INTER_AREA) for f in frames]
    estimator = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    grid = np.indices((h, w), dtype=np.float32)[::-1].transpose(1, 2, 0).copy()

    def warp(image, coordinates):
        return cv2.remap(
            image, coordinates, None, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101
        )

    def flow(i, j):
        v = estimator.calc(small[i], small[j], None)
        v *= (w / dim[0], h / dim[1])
        return cv2.resize(v, (w, h))

    y = frames[2].astype(np.float32)
    prediction = cv2.GaussianBlur(y, (5, 5), 0.61)
    residual = y - prediction
    groups = []
    for pair in ((1, 0), (3, 4)):
        total = np.zeros_like(y)
        weight = np.zeros_like(y)
        for j in pair:
            forward, reverse = flow(2, j), flow(j, 2)
            coords = grid + forward
            cycle = forward + warp(reverse, coords)
            drift = np.maximum(abs(cycle[:, :, 0]), abs(cycle[:, :, 1]))
            motion = np.maximum(abs(forward[:, :, 0]), abs(forward[:, :, 1]))
            observed = frames[j].astype(np.float32)
            mismatch = cv2.blur(abs(warp(observed, coords) - y), (5, 5))
            confidence = np.clip((1.25 - drift) / 0.95, 0, 1) * np.clip(
                (9 - motion) / 6, 0, 1
            )
            confidence *= np.clip((10 - mismatch) / 7, 0, 1)
            # Require genuine fractional sampling to contribute new information.
            phase = abs(forward - np.rint(forward))
            confidence *= np.clip(
                (np.maximum(phase[:, :, 0], phase[:, :, 1]) - 0.025) * 4, 0, 1
            )
            error = observed - warp(prediction, grid + reverse)
            error -= cv2.GaussianBlur(error, (7, 7), 1.3)
            correction = warp(error, coords)
            total += confidence * np.clip(correction, -8, 8)
            weight += confidence
        groups.append((total / np.maximum(weight, 0.001), weight))
    (past, wp), (future, wf) = groups
    support = np.minimum(1, np.minimum(wp, wf)) * np.clip(
        (6 - abs(past - future)) / 5, 0, 1
    )
    # Tether the reconstruction to the original edge. Reject opposite evidence.
    estimate = 0.5 * (past + future)
    limit = np.minimum(4, abs(residual) * 1.4)
    delta = np.clip(estimate, -limit, limit) * support
    delta[(past * future <= 0) | (delta * residual <= 0)] = 0
    return np.rint(delta * 16).astype(np.int8)
