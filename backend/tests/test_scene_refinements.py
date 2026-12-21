"""V16 refinements must preserve coverage and reject unsupported corrections."""

import cv2
import numpy as np
import pytest
import torch
from scene_render.finish import Finish, Profile
from scene_render.reconstruct import reconstruct
from scene_render.relight import Surfaces, edge_response, lens


def test_backprojection_support_and_limits():
    image = np.random.default_rng(12).integers(0, 255, (192, 240), dtype=np.uint8)
    image = cv2.GaussianBlur(image, (7, 7), 1)
    seq = [
        cv2.warpAffine(
            image,
            np.float32([[1, 0, x], [0, 1, 0]]),
            (240, 192),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REFLECT,
        )
        for x in (-1.4, -0.6, 0, 0.6, 1.4)
    ]
    residual = reconstruct(seq)
    assert residual.dtype == np.int8 and 0 < abs(residual).max() <= 64
    assert not reconstruct([image] * 5).any()
    assert not reconstruct([*seq[:3], image * 0, image * 0]).any()


@pytest.mark.parametrize(
    "key", ["sky_light", "material_shadows", "reconstruction", "optical_match", "shot_calibration"]
)
def test_option_is_bounded_and_independent(key):
    with pytest.raises(ValueError):
        Profile(0.85, 0, 0, **{key: 1.1})
    shape = (96, 160)
    img = np.random.default_rng(72).integers(10, 65, (*shape, 3), dtype=np.uint8)
    img[15:27] = [205, 162, 139]
    img[40:, :, 2] += 22
    mask = np.zeros((*shape, 1), np.uint8)
    mask[:, 40:120] = 255
    depth = np.zeros(shape, np.uint8)
    normals = (32, np.full((16, 16, 3), 0.55, np.float32))
    rec = np.full(shape, 48, np.int8)

    def render(strength):
        p = Profile(0.85, 12, 14, grain=0.7, **{key: strength})
        finish = Finish(p, shape, "cpu", depth)
        return finish.frame(img, mask, img, normals, [], 11, reconstruction=rec)

    control = render(0)
    a = render(1)
    assert not np.array_equal(a, control)
    np.testing.assert_array_equal(a, render(1))
    if key != "optical_match":
        np.testing.assert_array_equal(a[:, :35], control[:, :35])


def test_lens_and_temporal_guards():
    alpha = torch.ones((1, 96, 160))
    alpha[:, :, :24] = 0
    fg = torch.ones((3, 96, 160)) * 0.3
    fg[:, :, :24] = 1
    weights = torch.tensor([0.2126, 0.7152, 0.0722])[:, None, None]
    rows = torch.linspace(0, 1, 96)[None, :, None]
    # The off-stage white background cannot create an edge inside the subject.
    torch.testing.assert_close(edge_response(fg, alpha, weights, rows, 1), fg)
    torch.testing.assert_close(lens(fg, torch.ones_like(alpha), rows, 1), fg)
    surfaces = Surfaces(fg, alpha, weights, rows)
    out = surfaces.recover(fg, torch.ones_like(alpha) * 0.01, 1)
    assert (out[:, 25, 60] - fg[:, 25, 60]).max() < 0.002
    assert (out[:, 70, 60] - fg[:, 70, 60]).min() > 0.009
    torch.testing.assert_close(out[:, :, :26], fg[:, :, :26])


def test_blue_reflection_and_repeated_weave_protection():
    alpha = torch.ones((1, 108, 192))
    rows = torch.linspace(0, 1, 108)[None, :, None]
    weights = torch.tensor([0.2126, 0.7152, 0.0722])[:, None, None]
    rgb = torch.empty((3, 108, 192))
    rgb[:] = torch.tensor([0.023, 0.026, 0.048])[:, None, None]
    rgb[:, 48:54, 92:100] = torch.tensor([0.04, 0.05, 0.13])[:, None, None]
    rgb[:, 48:54, 80:87] = torch.tensor([0.3, 0.7, 0.8])[:, None, None]
    materials = Surfaces(rgb, alpha, weights, rows)
    corrected = materials.shadows(rgb, alpha * 0, alpha * 0, 1)
    assert corrected[2, 51, 96] < rgb[2, 51, 96] - 0.02
    torch.testing.assert_close(corrected[:, 51, 83], rgb[:, 51, 83])
    recovered = materials.recover(rgb, 0.01, 1)
    assert (recovered[:, 74, 125] - rgb[:, 74, 125]).max() < 0.002
