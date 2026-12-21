"""Exercise the stateful V17 controls on CPU with synthetic motion."""

import numpy as np
import pytest
import torch
from scene_render.coherence import History, edge_color, matte, weave_contrast
from scene_render.finish import Finish, Profile


@pytest.mark.parametrize("name", ["stable_materials", "shared_sensor", "stable_edges"])
def test_v17_bounds(name):
    with pytest.raises(ValueError):
        Profile(0.85, 0, 0, **{name: 1.1})


def test_coverage_and_history_reset():
    rows = torch.linspace(0, 1, 96)[None, :, None]
    src = torch.ones((3, 96, 160)) * 0.2
    src[2] = 0.5
    alpha = torch.zeros_like(src[:1])
    alpha[:, :, 50:120] = 1
    alpha[:, :, 49] = 0.45
    f = (src.permute(1, 2, 0).numpy() * 255).astype("uint8")
    history = History()
    for i in (0, 1):
        history.begin(f, i, alpha)
        result = matte(history, src, alpha, rows, 1)
        assert torch.equal(result[alpha == 0], alpha[alpha == 0])
        assert torch.equal(result[alpha == 1], alpha[alpha == 1])
        assert result.min() >= 0 and result.max() <= 1
    assert history.saved
    history.begin(f, 3, alpha)
    assert not history.saved
    clean = edge_color(src, alpha, 1)
    assert clean.shape == src.shape
    torch.testing.assert_close(clean[:, :, 75:85], src[:, :, 75:85])


def test_weave_gain_preserves_alpha_and_discards_cuts():
    torch.manual_seed(3)
    tex = torch.rand(3, 96, 160) * 0.055
    a = torch.ones_like(tex[:1])
    weights = torch.tensor([0.2126, 0.7152, 0.0722])[:, None, None]
    hist = History()
    for i in range(2):
        hist.begin(np.zeros((96, 160, 3), np.uint8), i, a)
        rgba = torch.cat([tex * (1 - 0.12 * i), a])
        out = weave_contrast(hist, rgba, a, weights, 1)
        assert torch.equal(out[3:], a)
        if i == 0:
            torch.testing.assert_close(out, rgba)
        else:
            assert out[0].std() > rgba[0].std()
    hist.begin(np.full((96, 160, 3), 255, np.uint8), 2, a)
    assert not hist.saved


def test_v17_full_pipeline_repeatable_and_clipped():
    shape = (96, 160)
    src = np.random.default_rng(9).integers(10, 78, (*shape, 3), dtype=np.uint8)
    alpha = np.zeros((*shape, 1), np.uint8)
    alpha[:, 34:129] = 255
    alpha[:, 33] = 130
    p = Profile(
        0.85,
        -4,
        14,
        stable_materials=0.90,
        stable_edges=0.85,
        shared_sensor=0.78,
        navy_detail=1,
        grain=0.75,
        bicubic=1,
        shot_calibration=0.28,
    )

    def render():
        f = Finish(p, shape, "cpu")
        return [f.frame(np.roll(src, i, 1), alpha, src, None, [], i) for i in range(3)]

    first, second = render(), render()
    np.testing.assert_array_equal(first, second)
    assert first[0].shape == src.shape and first[0].dtype == np.uint8
