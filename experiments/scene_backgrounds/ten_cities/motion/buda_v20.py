"""Várkert rakpart. One distant northbound Ganz on the upper Buda quay."""

import cv2 as cv
import numpy as np

from cities import blur, clean, ramp
from danube_v17 import BudapestV17
from danube_v19 import BudapestV19

TESTS = ("V20Empty", "V20Tram")
SPEC = {
    "length_m": 26.0,
    "height_m": 3.1,
    "speed_m_s": 10.7,
    "entry": 1.5,
    "vertical_px_m": 4.85,
    "along_px_m": 4.61,
    "recession_per_m": 0.00073,
}
# Native plate landmarks. The far retaining wall hides the bogies. Only
# foreground trunks and posts on the river side of the path occlude the body.
POLES = (
    (38, 2),
    (75, 1.3),
    (89, 1.5),
    (111, 2.1),
    (166, 3.8),
    (172, 1.6),
    (189, 2.1),
    (215, 2.8),
    (226, 3.1),
    (265, 3.7),
    (299, 1.4),
    (304, 1.5),
    (322, 3.3),
    (344, 4.5),
    (370, 1.5),
    (409, 2.2),
    (424, 1.3),
    (439, 2.1),
    (455, 1.6),
    (478, 3.3),
    (499, 1.6),
    (525, 1.4),
    (535, 1.8),
    (549, 2.1),
    (569, 2.4),
    (593, 2.4),
    (628, 2.1),
    (636, 1.6),
    (647, 2.7),
    (666, 3.8),
)


def project(m):
    return SPEC["along_px_m"] * m / (1 + SPEC["recession_per_m"] * m)


def body():
    # Supersampled side elevation in metres. Bodywork, cream clerestory,
    # separate vestibules and two flexible joints. Visibility comes from
    # the windows. Do not add a reflection, bloom or blinking lights.
    scale = 24
    im = np.zeros((5 * scale, 26 * scale, 4), "f")

    def rect(x, y, w, h, c):
        im[
            round(y * scale) : round((y + h) * scale),
            round(x * scale) : round((x + w) * scale),
        ] = (*c, 1)

    rect(0.1, 1.9, 25.8, 2.78, (161, 114, 41))
    rect(0, 2.23, 26, 2.08, (158, 112, 38))
    rect(0.1, 1.98, 25.8, 1.36, (173, 164, 144))
    rect(0.2, 1.88, 25.6, 0.19, (100, 103, 107))
    rect(0.1, 3.33, 25.8, 0.10, (89, 68, 48))
    rect(0.1, 4.50, 25.8, 0.35, (38, 41, 47))
    for x in (8.96, 16.78):
        rect(x, 1.97, 0.35, 2.69, (56, 53, 47))
    for i, (x0, x1) in enumerate(((0.13, 8.92), (9.27, 16.73), (17.08, 25.87))):
        step = (x1 - x0) / (6 if i == 1 else 7)
        for j in range(6 if i == 1 else 7):
            x = x0 + j * step
            rect(x + 0.06, 2.15, step - 0.12, 1.08, (42, 43, 48))
            gain = (0.50, 0.91, 1.0, 0.53, 0.37, 0.95, 0.91)[(j + 2 * i) % 7]
            rect(x + 0.14, 2.22, step - 0.28, 0.84, np.float32([254, 217, 158]) * gain)
            rect(x + 0.14, 2.9, step - 0.28, 0.19, (82, 69, 55))
            if j in (1, 5):
                rect(x + step / 2, 2.16, 0.11, 2.36, (68, 54, 43))
    rect(25.71, 3.58, 0.29, 0.22, (245, 222, 171))
    rect(0, 3.71, 0.20, 0.16, (163, 67, 41))
    rect(3.1, 1.69, 2.7, 0.25, (64, 64, 67))
    cv.polylines(
        im, [np.int32([[106, 42], [77, 20], [99, 6]])], False, (48, 48, 53, 1), 2
    )
    return blur(im, 1.95)


class Buda(BudapestV19):
    def __init__(self, key):
        # Start at the last shared river setup. Never load V18's ferry takes.
        BudapestV17.__init__(self)
        self.changes = "C"
        self.tram = key == "V20Tram"
        self.car = body()
        y, x = np.mgrid[404:464, :700].astype("f")
        self.u = x / (SPEC["along_px_m"] - x * SPEC["recession_per_m"])
        self.z = (y - (451.5 - 0.005 * x)) * (
            1 + SPEC["recession_per_m"] * self.u
        ) / SPEC["vertical_px_m"] + 5
        top = np.interp(
            x,
            [0, 70, 139, 178, 258, 320, 366, 443, 482, 533, 625, 699],
            [450, 449, 446, 447, 444, 447, 447, 448, 449, 446, 444, 445],
        ).astype("f")
        visible = 1 - ramp(y - top, -0.5, 0.6)
        for pole, radius in POLES:
            visible *= ramp(abs(x - pole), radius - 0.45, radius + 0.45)
        self.visible = visible
        bank, _, _ = clean("Budapest", cv.imread("C03b.png")[:, :, ::-1].astype("f"))
        self.raw = bank[404:464, :700]

    def draw_hull(self, frame, n, *unused):
        # The hook runs before the deck, foreground, Parth and camera pass.
        if not self.tram:
            return
        front = (n / 24 - SPEC["entry"]) * SPEC["speed_m_s"]
        if front <= 0:
            return
        u = (self.u - front + SPEC["length_m"]) * 24
        car = cv.remap(self.car, u, self.z * 24, cv.INTER_LINEAR)
        # Blur the change from the sharp bank. This leaves the existing
        # distant lens intact, including the light crossing a passing window.
        delta = (car[..., :3] - car[..., 3:] * self.raw) * self.visible[..., None]
        frame[404:464, :700] += blur(delta, self.optics.city)
