"""Budapest V9. Lens matching in the projected frame, before water compositing."""

import cv2 as cv
import numpy as np

from cities import H, W, blur, mix, ramp
from track_camera import PerspectiveKorzo, project_foreground


def source_layers():
    # Start with the unfiltered iron and ballast. Recover coverage only in
    # the windows above the track bed. The backing has baked-in still water.
    photo = cv.imread("Korzo.png")
    gray = cv.cvtColor(photo, cv.COLOR_BGR2GRAY).astype("f")
    rgb = photo[:, :, ::-1].astype("f") * np.float32([0.954, 0.994, 1.035])
    y, x = np.indices((H, W), dtype="f")
    post = np.minimum.reduce([abs(x - u) for u in (202, 840, 1474)])
    width = np.interp(
        y[:, 0],
        [481, 502, 532, 560, 575, 619, 629, 645],
        [6, 23, 29, 27, 43, 43, 38, 38],
    ).astype("f")[:, None]
    stem = (post < width) & (y >= 481)
    top = (abs(y - 597) <= 13) | ((post < 60) & (abs(y - 597) <= 23))
    # Lift the rear rail from its own design, retaining the open gaps.
    back = (abs(y - 551.5) <= 2.5) | (abs(y - 576) <= 3)
    for p in (
        51,
        151,
        264,
        355,
        439,
        527,
        611,
        695,
        778,
        913,
        996,
        1087,
        1163,
        1243,
        1326,
        1407,
        1526,
        1618,
    ):
        back |= (abs(x - p) < 10) & (y >= 534) & (y < 646)
    coverage = (1 - ramp(gray, 77, 119)) * (stem | top | back)
    core = (stem & (post < width - 5)) | (abs(y - 597) <= 9)
    alpha = np.maximum(np.maximum(core, coverage), ramp(y, 642, 647))
    return rgb, alpha, y, x, post


def refocus(original):
    rgb, alpha, y, x, _post = source_layers()
    raw = project_foreground(np.dstack((rgb * alpha[..., None], alpha)))

    # Isolate adjacent depth zones in the native view and project together.
    # Retain the right-hand post, lower foreground rail, kerb and ground.
    left = (abs(x - 202) < np.where(y > 757, 89, 56)) & (y >= 463) & (y < 852)
    cross = (abs(y - 597) < 24) & (abs(x - 1474) > 58)
    fixed = (abs(x - 1474) < np.where(y > 757, 95, 65)) & (y >= 463)
    fixed |= abs(y - 719) < 26
    for p in (526, 1164):
        fixed |= (abs(x - p) < 32) & (y >= 646) & (y <= 798)
    front = blur(project_foreground((left | cross).astype("f")[..., None]), 3.0)
    middle = project_foreground(((y > 515) & (y < 831) & ~fixed).astype("f")[..., None])
    middle = blur(middle, 3.5)
    # Filter premultiplied colour and coverage with identical kernels.
    # At 1080p, 1 native sigma corresponds to ~2.94 px of edge spread.
    track = project_foreground(ramp(y, 642, 672)[..., None])
    far = mix(blur(raw, 2.22), blur(raw, 3.25), track)
    near = blur(raw, 1.48)
    return mix(mix(original, far, middle), near, front)


class FocusKorzo(PerspectiveKorzo):
    hull_sigma = 4.42

    def __init__(self):
        super().__init__()
        self.fg = refocus(self.fg)
