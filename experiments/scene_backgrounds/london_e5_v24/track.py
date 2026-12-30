"""Measure the badge in the locked control, with no reference pixels in output."""

import cv2 as cv
import numpy as np


def locate(frames):
    # Frame 32 has a clear view of the left-aligned printed wordmark.
    tpl = cv.cvtColor(frames[32][99:143, 139:192], cv.COLOR_BGR2GRAY)
    samples = []
    for frame in frames:
        gray = cv.cvtColor(frame[55:176, 85:245], cv.COLOR_BGR2GRAY)
        _, score, _, (x, y) = cv.minMaxLoc(
            cv.matchTemplate(gray, tpl, cv.TM_CCOEFF_NORMED)
        )
        samples.append((1170 + 85 + x + 45, 780 + 55 + y + 48, score))
    a = np.array(samples)
    good = (a[:, 2] > 0.52) & (abs(a[:, 0] - 1355) < 34) & (abs(a[:, 1] - 924) < 24)
    if good.sum() < 150:
        raise ValueError("Cannot identify E5 badge")
    print("visible", good.sum(), "of", len(a))
    out = []
    for coord in a[:, :2].T:
        p = np.interp(np.arange(360), np.where(good)[0], coord[good])
        p = np.median(
            np.lib.stride_tricks.sliding_window_view(np.pad(p, 2, mode="edge"), 5), 1
        )
        out.append(np.interp(np.arange(375) * 24 / 25, np.arange(360), p))
    return np.array(out).T.astype("f")


if __name__ == "__main__":
    cap = cv.VideoCapture("../v23/V23I-English.mp4")
    frames = [cap.read()[1][780:, 1170:1510].copy() for _ in range(360)]
    cap.release()
    track = locate(frames)
    np.save("badge.npy", track)
    print(track.min(0), track.max(0), track[[33, 142, 156]])
