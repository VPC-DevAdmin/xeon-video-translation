"""Run with the pinned inputs from the V4 Wan staging directory."""

import cv2 as cv
import numpy as np

from fourth import Fourth, iron
from third import Third


def check():
    # Measure the line-spread function directly, before bloom and display.
    scene = Fourth.__new__(Fourth)
    scene.name = "Trafalgar"
    impulse = np.zeros((1080, 1920, 3), "f")
    impulse[481] = 1
    out, _ = scene.lens(impulse, impulse)
    xs = np.arange(635, 1910, 80)
    profile = out[:, xs, 0]
    sigma = np.sqrt(((np.arange(1080)[:, None] - 481) ** 2 * profile).sum(0))
    expected = 4.9 + (0.76 - 4.9) * (xs * 1672 / 1920 - 465) / 1207
    np.testing.assert_allclose(sigma, expected, atol=0.01)
    assert (np.diff(sigma) < 0).all()
    print("Facade sigma", sigma.round(2))
    # The time-of-travel field is strictly forward and fastest at the drop.
    d, s = Fourth.stream()
    assert np.all(np.diff(s) > 0)
    assert d[np.argmin(np.diff(s)) + 1] == 9
    assert np.min(np.diff(s)) < 0.1 * np.diff(s)[0]
    # Test the motion mask with a constant change. There must be no residual
    # rectangular holdout above a post, and no movement in the metal core.
    b = Fourth("Budapest", True)
    a = b.surface(np.ones_like(b.strip), 2.28)[:, :, 0]
    z = iron(b.x, b.y)
    band = (b.y > 540) & (b.y < 786)
    # The profile is a horizontal half-width at the joints. Use true 2D
    # distance here to exclude the optical transition on sloping corners.
    inside = cv.distanceTransform((z > 0).astype("uint8"), cv.DIST_L2, 5)
    outside = cv.distanceTransform((z <= 0).astype("uint8"), cv.DIST_L2, 5)
    assert np.max(a[band & (inside > 6)]) < 0.05
    assert np.min(a[band & (outside > 6)]) > 0.95
    assert a[514 - 388, 437] > 0.98
    assert a[640 - 388, 437] < 0.02
    print("Post and open water checks passed")
    # A change of architecture and water must leave the locked rail intact.
    square = Fourth("Trafalgar", True)
    old = Third("Trafalgar", True)
    np.testing.assert_allclose(square.base[600:], old.base[600:], rtol=0, atol=1e-5)
    print("Terrace unchanged")


if __name__ == "__main__":
    check()
