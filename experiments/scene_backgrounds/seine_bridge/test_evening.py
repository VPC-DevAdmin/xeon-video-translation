"""Checks for the three changes independent of camera grain and compression."""

import numpy as np
from river import Scene
from seine_c import Evening, course, lamp_energy


def test_projection_and_wake():
    view = Evening()
    t = np.arange(0, 5.61, 0.04)
    x, y, s = course(t)
    assert np.all(np.diff(x) < 0) and np.all(np.diff(y) > 0)
    assert 1 < s[-1] / s[0] < 1.08
    assert course(5.25)[0] > 0 and course(5.6)[0] < 0
    for sec in [0, 2.5, 5.8, 8, 12.1]:
        frame = view.base.copy()
        view.tour(frame, sec)
        delta = abs(frame - view.base).max(2)
        assert not delta[485:].any()
        if sec == 5.8:
            assert delta[391:406, :38].max() < 1
            assert delta[409:448, :38].max() > 14
        if sec == 12.1:
            assert not delta.any()


def test_material_and_lamps():
    old = Scene()
    new = Evening()
    light = lamp_energy()
    assert light.shape == (160, 1920, 3)
    assert light.max() > 1.0 and light.min() >= 0
    assert light[79:84, 257:265, 0].max() > 2.0
    assert light[79:84, 257:265, 2].max() < 0.9
    assert np.array_equal(new.depth, old.depth)
    assert np.array_equal(new.water, old.water)
    assert np.array_equal(new.base[:300], old.base[:300])
    assert np.array_equal(new.base[847:], old.base[847:])
    gap = new.water[540:737] > 0.9
    a, b = [s.base[540:737] for s in (old, new)]
    assert np.abs(a[~gap] - b[~gap]).mean() > 4
    assert np.abs(new.base[503:526] - old.base[503:526]).mean() > 6
    for t in [0.1, 5.2, 12.9]:
        f = new.draw(t)
        assert np.array_equal(f[486:537], new.base[486:537].round().astype("uint8"))
