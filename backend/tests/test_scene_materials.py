"""V19 controls are opt-in and preserve the original image geometry."""

import numpy as np
import pytest
import torch
from scene_render.coherence import History
from scene_render.finish import Finish, Profile
from scene_render.relight import Surfaces


@pytest.mark.parametrize("key", ["face_light", "supported_texture", "cloth_depth"])
def test_v19_ranges(key):
    assert getattr(Profile(0.85, 0, 0), key) == 0
    for bad in (-0.001, 1.2, float("nan")):
        with pytest.raises(ValueError):
            Profile(0.85, 0, 0, **{key: bad})


def setup_scene():
    h, w = 192, 240
    rows = torch.linspace(0, 1, h)[None, :, None]
    rgb = torch.zeros((3, h, w))
    rgb[:, :78] = torch.tensor([0.4, 0.26, 0.17])[:, None, None]
    rgb[:, 78:] = torch.tensor([0.021, 0.027, 0.045])[:, None, None]
    alpha = torch.ones_like(rgb[:1])
    alpha[:, :, :10] = 0
    s = Surfaces(rgb, alpha, torch.tensor([0.2126, 0.7152, 0.0722])[:, None, None], rows)
    hist = History()
    hist.begin(np.zeros((h, w, 3), np.uint8), 0, alpha)
    return rgb, s, hist


def test_v19_tonal_regions():
    rgb, s, hist = setup_scene()
    zero = torch.zeros_like(s.y)
    light = s.face_light(zero, zero, hist, 1)
    assert light[:, 66, 100] < 0.9
    torch.testing.assert_close(light[:, :32], torch.ones_like(light[:, :32]), atol=0.001, rtol=0)
    assert (light[:, 100:] == 1).all()
    shadows = s.cloth_depth(rgb, zero, zero, hist, 1)
    assert (shadows[:, :70] == 1).all()
    assert (shadows[:, :, :10] == 1).all() and shadows[:, 125, 100] < 0.95
    rgb[:, :, 100:110] = 0.85
    assert (s.cloth_depth(rgb, zero, zero, History(), 1)[:, :, 100:110] == 1).all()


def test_v19_texture_requires_temporal_support_and_preserves_features():
    rgb, s, hist = setup_scene()
    rgb[:, :, ::2] += 0.012
    zero = torch.zeros_like(s.y)
    assert not s.texture(rgb, zero, hist, 1).any()
    delta = zero + 0.01
    delta[:, :, 1::2] *= -1
    effect = s.texture(rgb, delta, history_with_motion(0, s), 1)
    assert (effect * delta >= 0).all() and effect.abs().max() <= 4 / 255
    assert effect[:, 28].abs().sum() > 0 and effect[:, 125].abs().sum() > 0
    assert not effect[:, 40:46].any() and not effect[:, 60:71].any()
    assert not effect[:, :, :10].any()
    assert (
        s.texture(rgb, delta, history_with_motion(1, s), 1).abs().sum() < 0.2 * effect.abs().sum()
    )


def history_with_motion(speed, s):
    h = History()
    h.begin(np.zeros((*s.y.shape[1:], 3), np.uint8), 0, s.alpha)
    h.motion = torch.full_like(s.y, speed)
    return h


def test_v19_cache_dependency():
    f = Finish(Profile(0.85, 0, 0, supported_texture=1), (96, 160), "cpu")
    src = np.zeros((96, 160, 3), np.uint8)
    with pytest.raises(ValueError, match="native-grid detail"):
        f.frame(src, src[:, :, :1], src, None, [], 0)
