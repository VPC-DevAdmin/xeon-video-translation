"""London E5 calibrated far plane. Keep the rail, paving and bricks in front of the bridge."""

import numpy as np

y, x = np.mgrid[:1080, :1920]


def ramp(distance):
    return np.clip(distance / 16, 0, 1)


far = ramp(x - 177) * ramp(765 - x) * ramp(590 - 0.074 * x - y)
far *= 1 - ramp(150 - y) * ramp(406 - x)
np.save("defocus.npy", np.rint(far * 255).astype(np.uint8))
