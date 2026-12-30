import numpy as np
import pytest
import torch
from scene_render.finish import Finish, Profile
from trials import GAIN, VARIANTS, London


def test_grain_preserves_speaker_and_scales_partial_coverage():
    shot = London(Profile(1, 0, 0), (32, 32), "cpu")
    noise = torch.ones((3, 32, 32))
    mask = torch.tensor([[[0.0, 0.5, 1.0]]])
    shot.flags = "C"
    assert shot.finish_noise(noise, mask, 7, 3) is noise
    shot.flags = VARIANTS["V22Mix"]
    result = shot.finish_noise(noise, mask, 7, 3)
    assert result[0, 3, 7:10].tolist() == pytest.approx([GAIN, (GAIN + 1) / 2, 1.0])
    assert result[:, 4, 7].tolist() == pytest.approx([GAIN] * 3)
    assert noise.min() == 1


@pytest.mark.parametrize(
    "depth,row,sigma", [(0, 89, 0.8), (0, 30, 1.0), (255, 30, 1.2)]
)
def test_focus_width(depth, row, sigma):
    shot = London(
        Profile(1, 0, 0), (100, 100), "cpu", np.full((100, 100), depth, np.uint8)
    )
    shot.flags = "C"
    shot.plate = lambda x: (x, 0)
    # Above the haze threshold to isolate the kernel.
    a = torch.full((3, 100, 100), 0.7)
    a[:, :, 50] = 1
    kernel = shot.focus_background(a)[0, row, 45:56] - 0.7
    assert kernel.sum().item() == pytest.approx(0.3, abs=1e-5)
    assert (
        (kernel * torch.arange(-5, 6) ** 2).sum() / kernel.sum()
    ).sqrt().item() == pytest.approx(sigma, abs=0.001)


def test_no_effect_by_default():
    shot = London(Profile(1, 0, 0), (64, 64), "cpu")
    shot.flags = ""
    a = torch.rand(3, 64, 64)
    assert torch.equal(shot.focus_background(a), Finish.focus_background(shot, a))
    assert VARIANTS["V22Mix"] == "ABCDE"
    assert VARIANTS["V22Select"] == "ABCD"


def test_pier_mount_and_extent():
    import pier

    x0, y0, x1, y1 = pier.BASEPLATE
    assert 1230 < x0 < x1 < 1425
    assert 0 < y0 < y1 < 210
    im = np.full((1080, 1920, 3), 160, np.uint8)
    im[69:229, 1193:1256] = 22
    patch = pier.seat(im)
    assert im[80, 1215, 0] == 22
    im[pier.ROI] = patch
    assert im[80, 1215, 0] == 160
    assert im[80, 1318, 0] == 22
    assert (im[282:] == 160).all()
