"""Duna-korzó foreground in the registered 1672 x 941 Budapest camera."""

import cv2 as cv
import numpy as np

from cities import H, W, blur, mix, ramp
from danube import Danube

# Source pixels use a 25 Hz clock. The delivered still IDs are 24 Hz.
FRAMES = (0, 138, 300)


def source_offset(n):
    return (2 * n + 1) * 25 // 48


def lens_sigma(distance):
    # Match the per-axis variance of a circular defocus disc. Approximate
    # full-frame 32 mm, focus on the eyes at 1.30 m, f/2.2. Units at 1080p.
    return 1920 / 36 * 32**2 / (2.2 * (1300 - 32)) * abs(1 - 1.30 / distance) / 4


def foreground(optical):
    photo = cv.imread("Korzo.png")
    if photo is None or photo.shape != (H, W, 3):
        raise ValueError("Expected the registered Korzo plate")
    rgb = photo[:, :, ::-1].astype("f") * np.float32([0.954, 0.994, 1.035])
    y, x = np.indices((H, W), dtype="f")
    # The ballast, tracks, parapet and pavement are opaque. Between the
    # posts replace every water sample including those under both rails.
    post = np.minimum.reduce([abs(x - i) for i in (202, 840, 1474)])
    end = np.interp(
        y[:, 0],
        [481, 502, 532, 560, 575, 619, 629, 645],
        [6, 23, 29, 27, 43, 43, 38, 38],
    ).astype("f")[:, None]
    front = (post < end) & (y >= 481)
    band = (y >= 584) & (y <= 610)
    front |= band | ((post < 60) & (y >= 574) & (y <= 620))
    # Gate using luminance only inside the measured trim outlines. Include
    # metallic highlights in the cores of the finials and rail.
    gray = cv.cvtColor(photo, cv.COLOR_BGR2GRAY).astype("f")
    cover = 1 - ramp(gray, 77, 119)
    cover = np.maximum(
        cover,
        (front & ((post < end - 5) | (band & (y >= 588) & (y <= 606)))).astype("f"),
    )
    back = (
        (y >= 534) & (y < 646) & (((y >= 549) & (y <= 554)) | ((y >= 573) & (y <= 579)))
    )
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
    a = np.maximum(cover * (front | back), ramp(y, 642, 647))
    near = front | (y >= 837) | ((post < 39) & (y >= 620)) | ((y >= 704) & (y <= 732))
    for p in (526, 1164):
        near |= (abs(x - p) < 22) & (y >= 659) & (y <= 790)
    # Blend defocus in premultiplied space. Keep the river out of the
    # convolution, including where tracks meet the opposite guardrail.
    rgba = np.dstack((rgb * a[..., None], a))
    if not optical:
        return blur(rgba, 4.22)

    def plane(d):
        return blur(rgba, lens_sigma(d) * W / 1920)

    distance = mix(plane(10), plane(4.5), ramp(y, 645, 835))
    return mix(distance, plane(3.05), blur(near.astype("f"), 3.7))


class Korzo(Danube):
    def __init__(self, optical=False):
        self.optical = optical
        super().__init__("Budapest")
        self.base[388:806] = self.strip
        self.visibility.fill(1)
        self.fg = foreground(optical)

    def lens(self, linear, original):
        base = super().lens(linear, original)
        if not self.optical:
            return base
        # Preserve the existing water reconstruction and lighting. Use the
        # same optical limit on the distant bridge and skyline.
        y = np.arange(len(linear), dtype="f")[:, None]
        return mix(blur(linear, lens_sigma(400)), base, ramp(y, 450, 555))

    def river(self, frame, n, t, wan_frame):
        super().river(frame, n, t, wan_frame)
        frame[:] = frame * (1 - self.fg[..., 3:]) + self.fg[..., :3]


if __name__ == "__main__":
    for optical in (False, True):
        plate = Korzo(optical)
        for n in FRAMES:
            assert int((source_offset(n) + 0.5) * 24 / 25) == n
            assert cv.imwrite(
                f"plate-{int(optical)}-{n}.png", plate.draw(n)[:, :, ::-1]
            )
