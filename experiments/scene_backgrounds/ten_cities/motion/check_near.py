"""Check Line 2 plate-space projection and timing. Run from worker assets."""

import numpy as np

from pest_tram import (
    ENTRY,
    FAR_OFFSET,
    GAUGE,
    LEFT,
    LENGTH,
    RIGHT,
    SPEED,
    WIRE,
    along,
    front,
    overhead,
    project,
)


def verify():
    # Observed near-track centre lines averaged across each 40 px strip.
    for column, outer, inner in [(373, 928, 863), (781, 915, 853), (1550, 891, 833)]:
        for y, v in ((outer, -GAUGE / 2), (inner, GAUGE / 2)):
            u = along(column, v)
            x0, y0 = project(u, 0, v)
            assert abs(x0 - column) < 1e-4 and abs(y0 - y) < 3, (column, y, y0)
    x = np.arange(1920, dtype="f")
    for v in (0, FAR_OFFSET):
        u = along(x, v)
        q, y = project(u, WIRE, v)
        assert np.max(np.abs(q - x)) < 0.001
        print("Contact wire at nominal height", v, y.min(), y.max())
        if not v:
            assert y.max() < 0
    contact = overhead()
    assert contact.shape == (128, 1920, 1)
    assert np.count_nonzero(contact[-1]) == 0
    for take in ENTRY:
        t = np.arange(360) / 24
        positions = front(take, t)
        assert np.allclose(np.diff(positions), SPEED / 24)
        visible = (positions >= LEFT) & (positions - LENGTH <= RIGHT)
        assert visible.any()
        print(take, "envelope", t[visible].min(), t[visible].max(), "seconds")
    assert np.allclose(front("A", t), front("C", t + 7.5))


if __name__ == "__main__":
    verify()
