import numpy as np
from seine_skin import fine, supported


def test_repeatable_band():
    g = np.random.default_rng(33).integers(115, 124, (78, 80), dtype=np.uint8)
    v = supported(g, [g] * 4)
    assert abs(v).max() <= 5 and v.std() > 0.4
    assert (v * fine(g.astype("f")) >= 0).all()
    uniform = np.full_like(g, 117)
    assert abs(supported(uniform, [g] * 4)).max() < 0.001
    assert abs(supported(g, [uniform] * 4)).max() < 0.001


def test_reject_new_features():
    g = np.full((80, 80), 120, "uint8")
    g[:, 40:] = 126
    occlusion = np.full_like(g, 30)
    assert abs(supported(g, [occlusion, occlusion, g, g])).max() < 0.05
