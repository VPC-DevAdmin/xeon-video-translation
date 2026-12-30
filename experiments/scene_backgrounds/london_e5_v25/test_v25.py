"""CPU-only checks for masked restoration and local lighting."""

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.extend(str(ROOT / ("london_e5_v" + n)) for n in ("24", "23", "22", "20"))
from cheek import average, support
from v25 import diffuse_card, tint


def test_preserve_facial_features():
    mask = support()
    assert mask.max() == 1
    assert not mask[:28].any() and not mask[82:, :69].any()
    assert not mask[:, :24].any()


def test_average_retains_consistent_detail_but_suppresses_an_isolated_glint():
    gray = np.full((48, 48), 100, "uint8")
    signal = np.zeros_like(gray, "f")
    signal[19, 15] = 3
    frames = [(gray, signal.copy()) for _ in range(5)]
    frames[2][1][12, 22] = 4
    out = average(frames)
    assert np.isclose(out[19, 15], 3)
    assert 0 < out[12, 22] < 1.2


def test_color_preserves_luminance_and_highlights():
    fg = torch.tensor([0.012, 0.014, 0.034])[:, None, None].expand(3, 280, 280).clone()
    fg[:, 202, 250] = 0.9
    w = torch.tensor([0.2126, 0.7152, 0.0722])[:, None, None]
    x = torch.arange(280)[None, None, :]
    out = tint(fg, torch.ones_like(fg[:1]), x, x.transpose(1, 2), w)
    assert torch.allclose((fg * w).sum(0), (out * w).sum(0))
    assert out[2, 207, 159] < fg[2, 207, 159]
    assert torch.equal(out[:, 202, 250], fg[:, 202, 250])


def test_card_exclusions():
    card = torch.tensor([0.105, 0.10, 0.18])[:, None, None].expand(3, 160, 160).clone()
    card[:, 90:100, 70:80] = torch.tensor([0.50, 0.25, 0.09])[:, None, None]
    x = torch.arange(160)[None, None, :] - 80
    out = diffuse_card(card, x, x.transpose(1, 2))
    assert out[1, 112, 71] > card[1, 112, 71]
    assert torch.equal(out[:, 90:100, 70:80], card[:, 90:100, 70:80])
    assert torch.equal(out[:, 139, 116], card[:, 139, 116])
    assert torch.equal(out[:, :78], card[:, :78])


def test_no_falling_leaves_keeps_shared_camera(monkeypatch):
    from treatment import Study
    from v25 import London25

    flags = []
    monkeypatch.setattr(Study, "prepare", lambda self, options: flags.append(options))
    London25.__new__(London25).prepare("ABCDEFGHI")
    assert flags == ["ABCDEFGH"]
