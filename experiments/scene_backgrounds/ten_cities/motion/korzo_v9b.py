"""V9b. Resolve the two depths of the Korzo before filtering either one."""

import cv2 as cv
import numpy as np

from cities import blur, mix, ramp
from korzo import Korzo
from korzo_v9 import FocusKorzo, source_layers
from track_camera import project_foreground


def ironwork(y, x, post):
    # Half-widths measured in the registered, unprojected Korzo plate.
    # Follow the shaft, the hardware at both rails and the stepped foot.
    def profile(distance, points):
        rows, widths = zip(*points)
        w = np.interp(y[:, 0], rows, widths, left=-1, right=-1).astype("f")
        return np.clip(w[:, None] + 0.5 - distance, 0, 1)

    uprights = profile(
        post,
        [
            (481, 7),
            (500, 24),
            (526, 29),
            (540, 25),
            (549, 20),
            (564, 34),
            (572, 36),
            (576, 55),
            (583, 58),
            (609, 58),
            (617, 53),
            (620, 39),
            (627, 33),
            (699, 35),
            (702, 48),
            (706, 53),
            (731, 53),
            (736, 49),
            (739, 36),
            (775, 38),
            (785, 44),
            (794, 52),
            (803, 52),
            (808, 62),
            (826, 69),
            (831, 74),
            (845, 74),
            (850, 55),
        ],
    )
    braces = profile(
        np.minimum(abs(x - 526), abs(x - 1164)),
        [
            (660, 3),
            (671, 12),
            (685, 10),
            (697, 8),
            (708, 21),
            (730, 21),
            (742, 10),
            (753, 9),
            (765, 12),
            (784, 7),
            (789, 2),
        ],
    )
    return np.maximum(uprights, braces)


def behind_iron(raw, uprights):
    # Continue each horizontal track across hidden columns BEFORE perspective
    # projection. The fill is only sampled by the blur close to an occlusion.
    blocked = cv.dilate((uprights > 0).astype("uint8"), np.ones((5, 5), "uint8"))
    row, col = np.nonzero(blocked)
    x = np.arange(raw.shape[1], dtype=np.int32)
    left = np.maximum.accumulate(np.where(blocked, -1, x), axis=1)[row, col]
    right = np.minimum.accumulate(np.where(blocked, len(x), x)[:, ::-1], axis=1)[
        :, ::-1
    ][row, col]
    back = raw.copy()
    weight = ((col - left) / (right - left)).astype("f")
    back[row, col] = mix(raw[row, left], raw[row, right], weight)
    # Replace the two opaque crossbars with their surroundings. Interpolate
    # coverage too, so moving river remains visible through the rear fence.
    for start, end in ((581, 613), (704, 733)):
        t = np.linspace(0, 1, end - start + 1, dtype="f")[:, None]
        back[start : end + 1] = mix(back[start], back[end], t)
    return back


def continuous_foreground():
    rgb, alpha, y, x, post = source_layers()
    raw = np.dstack((rgb * alpha[..., None], alpha))
    uprights = ironwork(y, x, post)
    bars = (abs(y - 597) <= 13) | (abs(y - 719) <= 11)
    cover = np.maximum(uprights, bars)
    back = project_foreground(behind_iron(raw, uprights))
    # Only scene depth sets the rear kernel. It never depends on proximity
    # to a post. Keep the stone kerb on the near side of the track bed.
    depth = project_foreground(ramp(y, 642, 672)[..., None])
    kerb = project_foreground(ramp(y, 815, 844)[..., None])
    rear = mix(blur(back, 2.22), blur(back, 3.25), depth)
    rear = mix(rear, blur(back, 1.85), kerb)
    iron = blur(project_foreground(raw * cover[..., None]), 1.55)
    return iron + rear * (1 - iron[..., 3:])


class ContinuousKorzo(Korzo):
    hull_sigma = FocusKorzo.hull_sigma

    def __init__(self):
        super().__init__(optical=True)
        self.fg = continuous_foreground()
