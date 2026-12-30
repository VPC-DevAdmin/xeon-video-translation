"""Motion checks in native plate pixels before applying the lens and grain."""

import cv2 as cv
import numpy as np
import pytest
from river import Scene


@pytest.fixture(scope="module")
def scene():
    return Scene()


def test_ripples_confined_to_open_water(scene):
    a = scene.draw(7.2)
    b = scene.draw(12.4)
    delta = cv.absdiff(a, b).max(2)
    assert not delta[485:539].any()
    assert not delta[546:737, 620:1047].any()
    assert not delta[548:736, 132:150].any()
    assert not delta[751:].any()
    assert delta[380:470, 120:500].mean() > 4
    assert delta[591:625, 178:206].mean() > 1
    assert delta[400:446, 1385:1470].mean() > 1


def test_boat_exits_and_wake_decays(scene):
    def delta(t):
        f = scene.base.copy()
        scene.tour(f, t)
        return np.abs(f - scene.base).max(2)

    d0 = delta(0)
    d3 = delta(3)
    assert d0[389:420, 209:288].mean() > 40
    assert d3[389:420, 209:288].mean() < 1
    assert d3[389:420, 8:100].mean() > 40
    assert not d0[485:].any()
    # Test the former cabin at the edge, clear of the expanding wake.
    assert delta(6)[390:410, :55].max() < 0.01
    assert delta(6)[425:438, 1:38].mean() > 1
    assert delta(13).max() == 0


def test_traffic_and_masks(scene):
    f = scene.base.copy()
    for t in (0, 1.1, 3.76, 6.04, 10.36, 14.96):
        f[:] = scene.base
        scene.traffic.draw(f, t)
        delta = np.abs(f - scene.base).max(2)
        assert not delta[:227].any() and not delta[264:].any()
        assert not delta[:, 605:626].any()
        assert not delta[:, 1332:1348].any()
        assert delta[:, 0:1550].max() > 60
    np.testing.assert_array_equal(scene.draw(2.04), scene.draw(2.04))
