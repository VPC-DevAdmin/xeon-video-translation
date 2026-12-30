"""Composite forward-time, full-colour Wan footage into the Trafalgar plate."""

import cv2 as cv
import numpy as np

from cities import blur, ramp
from fourth import sample

Y, X = np.mgrid[:196, :224].astype("f")
STARTS = (0, 87, 174, 261)


def coverage():
    # Coordinates on the 224 x 196 native crop. The opaque stone lip, centre
    # stem and lower rim remain in the locked shot. These mattes never move.
    plume = (1 - ramp(abs(X - 90), 19, 28)) * ramp(Y, 21, 32) * (1 - ramp(Y, 102, 106))
    mist = (
        ramp(Y, 91, 103)
        * (1 - ramp(Y, 105, 109))
        * ramp(X, 17, 40)
        * (1 - ramp(X, 135, 159))
    )
    depth = np.sqrt(np.clip((Y - 108) / 59, 0, 1))
    radius = 66 + 16 * depth
    side = abs(X - 88)
    # Wider toward the basin. Thin strands also cross the face of the bowl.
    sheet = (
        (1 - ramp(side, radius - 1, radius + 6))
        * ramp(Y, 106, 111)
        * (1 - ramp(Y, 169, 174))
    )
    stem = 1 - ramp(side, 22, 34)
    sheet *= 1 - 0.96 * stem * ramp(Y, 126, 136)
    impact = ramp(Y, 162, 168) * (1 - ramp(Y, 169, 174)) * (1 - ramp(side, 82, 91))
    impact *= ramp(side, 20, 40)
    return np.maximum.reduce([plume, mist, sheet, impact])


def read_take(i):
    cap = cv.VideoCapture(f"bowl{i}-a.mp4")
    if cap.get(cv.CAP_PROP_FPS) != 24:
        raise ValueError("Missing 24 fps Wan fountain take")
    seq = []
    while True:
        good, frame = cap.read()
        if not good:
            break
        seq.append(
            cv.resize(frame, (224, 196), interpolation=cv.INTER_AREA)[:, :, ::-1]
        )
    cap.release()
    if len(seq) != 101:
        raise ValueError("Truncated Wan take")
    return np.float32(seq)


def align(take):
    # Match only on fixed stone, away from falling water. Use a smoothed
    # correction to avoid camera jitter from changing specular highlights.
    stone = np.s_[13:92, 156:218, 1]
    template = take[0][stone].copy()
    shifts = []
    for f in take:
        score = cv.matchTemplate(f[7:98, 150:224, 1], template, cv.TM_CCOEFF_NORMED)
        _, confidence, _, (x, y) = cv.minMaxLoc(score)
        if confidence < 0.72:
            raise ValueError("Lost Trafalgar plinth")
        shifts.append([x - 6, y - 6])
    shifts = cv.GaussianBlur(np.float32(shifts), (1, 11), 2.1)
    if abs(shifts).max() > 4:
        raise ValueError("Camera drift in water take")
    result = np.stack(
        [sample(f, X + dx, Y + dy) for f, (dx, dy) in zip(take, shifts, strict=True)]
    )
    return result


class Fountain:
    def __init__(self):
        self.mask = coverage()
        self.frames = []
        for i in range(4):
            clip = align(read_take(i))
            # Match the median plume height once per take about the nozzle.
            # Individual drops and the movement at the top remain intact.
            tips = [
                np.flatnonzero((im[8:90, 71:110, 1] > 137).sum(1) >= 5) for im in clip
            ]
            if any(not len(tip) for tip in tips):
                raise ValueError("Lost water jet")
            dy = float(np.median([tip[0] + 8 for tip in tips])) - 37
            shift = dy * np.clip((104 - Y) / 67, 0, 1) * (1 - ramp(abs(X - 90), 20, 29))
            clip = np.stack([sample(im, X, Y + shift) for im in clip])
            # Two takes have markedly shorter effective exposure. Average
            # adjacent samples on those takes to match the other two.
            if i in (1, 2):
                clip[1:-1] = 0.5 * clip[1:-1] + 0.25 * (clip[:-2] + clip[2:])
            # Match only the spatially broad exposure change between takes.
            # Inside the water matte all RGB detail comes from the video.
            if i == 0:
                reference = clip[0].copy()
            offset = blur(reference - clip.mean(axis=0), 7.5)
            self.frames.append(clip[2:] + offset)
        self.psf = 1.42
        self.alpha = blur(self.mask, self.psf)
        self.correction = None

    def at(self, n):
        if not 0 <= n < 360:
            raise IndexError(n)
        k = min(3, n // 87)
        pos = n - STARTS[k]
        current = self.frames[k][pos]
        if k and pos < 12:
            current = cv.addWeighted(
                self.frames[k - 1][pos + 87],
                1 - float(ramp(pos, 0, 11)),
                current,
                float(ramp(pos, 0, 11)),
                0,
            )
        return current

    def draw(self, frame, n):
        dest = frame[396:592, :224]
        if self.correction is None:
            ref = cv.imread("bowl.png")[:, :, ::-1].astype("f")
            # Carry the original lens grade and basin lights through the insert.
            self.correction = blur(dest - blur(ref, self.psf), 4)
        video = self.at(n) + self.correction
        rgb = blur(video * self.mask[..., None], self.psf)
        dest[:] = dest * (1 - self.alpha[..., None]) + rgb
