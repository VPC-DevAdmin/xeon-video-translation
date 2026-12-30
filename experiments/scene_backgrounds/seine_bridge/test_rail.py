"""Guard the silhouette, water-only movement and two foreground alternatives."""

import sys
from pathlib import Path

import numpy as np
import torch
from seine_d import Silver
from seine_rail import RAIL, Rail

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "shared"))
from seine_finish import gaussian, soft_matte, tinted_black


def test_registration_and_motion():
    old = Silver()
    new = Rail()
    # Sample inside both flared bases and the visible water behind them.
    for y, left, right in [
        (730, 187, 196),
        (729, 1371, 1386),
        (729, 1480, 1491),
        (733, 1588, 1598),
    ]:
        assert new.water[y, left + 3 : right - 2].min() > 0.95
        assert new.water[y, left - 6] < 0.05 and new.water[y, right + 6] < 0.05
    assert np.all(new.depth[RAIL] == np.float32(0.03))
    first = new.draw(0)
    for t in [0, 4.2, 10.8, 14.96]:
        frame = new.draw(t)
        control = old.draw(t)
        np.testing.assert_array_equal(frame[:530], control[:530])
        np.testing.assert_array_equal(frame[751:], control[751:])
        change = abs(frame[RAIL].astype("f") - first[RAIL])
        assert not change[new.water[RAIL] == 0].any()
        if t:
            assert change[new.water[RAIL] > 0.99].mean() > 0.5


def test_focus_and_matte():
    v = torch.ones((1, 60, 80))
    v[:, :, :20] = 0
    m = soft_matte(v)
    assert abs((v - m).sum() / 60 - 1) < 0.05
    assert (m[:, :, 1:] - m[:, :, :-1]).min() >= -0.00001
    assert torch.allclose(
        gaussian(torch.ones_like(v), 2.5), torch.ones_like(v), atol=1e-5
    )


def test_foot_and_midtone():
    x = torch.arange(256).view(1, 1, 256).expand(3, 1, 256) / 255
    y = tinted_black(x)
    torch.testing.assert_close(y[:, 0, 0] * 255, torch.tensor([11.0, 13.0, 17.0]))
    torch.testing.assert_close(y[:, :, 128:], x[:, :, 128:])
    assert (y[:, :, 1:] - y[:, :, :-1]).min() > 0
