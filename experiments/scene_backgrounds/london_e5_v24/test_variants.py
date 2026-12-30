"""CPU-only regression checks for London V24."""

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.extend(str(ROOT / ("london_e5_v" + n)) for n in ("23", "22", "20"))
from masonry import brickwork
from variants import EVENTS, FALLS, card_light, neutralize, patch


def test_hair_protects_brow_and_preserves_luma():
    fg = torch.tensor([0.01, 0.015, 0.045])[:, None, None].expand(3, 256, 256)
    w = torch.tensor([0.2126, 0.7152, 0.0722])[:, None, None]
    x = torch.arange(256)[None, None, :]
    out = neutralize(fg, torch.ones_like(fg[:1]), x, x.transpose(1, 2), w)
    assert out[2, 111, 208] < fg[2, 111, 208]
    assert torch.equal(out[:, 198, 211], fg[:, 198, 211])
    assert torch.allclose((out * w).sum(0), (fg * w).sum(0))


def test_badge_excludes_fingers_code_and_panel():
    fg = torch.tensor([0.08, 0.08, 0.19])[:, None, None].expand(3, 160, 160).clone()
    fg[:, 85:95, 70:80] = torch.tensor([0.51, 0.28, 0.12])[:, None, None]
    x = torch.arange(160)[None, None, :] - 80
    out = card_light(fg, x, x.transpose(1, 2))
    assert out[1, 113, 71] > fg[1, 113, 71]
    assert torch.equal(out[:, 85:95, 70:80], fg[:, 85:95, 70:80])
    assert torch.equal(out[:, 139, 116], fg[:, 139, 116])
    assert torch.equal(out[:, :78], fg[:, :78])


def test_eyes_lips_outside_cheek():
    assert (
        patch(
            torch.tensor([261, 201]), torch.tensor([201, 298]), 270, 266, 57, 47
        ).sum()
        == 0
    )


def test_leaf_paths():
    assert FALLS[2] == EVENTS[2]
    for a, b in zip(FALLS[:2], EVENTS[:2]):
        assert b.width > a.width and b.drift < a.drift
        pts = np.array(
            [b.pose(t) for t in np.linspace(b.start, b.start + b.duration, 250)]
        )
        assert pts[:, 0].max() < 480 and pts[0, 1] < -40 and pts[-1, 1] > 1120
        assert (np.diff(pts[:, 1]) > 0).all()


def test_masonry_excludes_steel_and_window():
    im = np.full((1080, 1920, 3), 100, np.uint8)
    tex = np.random.default_rng(11).integers(30, 230, (620, 1254, 3), dtype=np.uint8)
    out = brickwork(im, tex)
    assert np.array_equal(out[55:174, 1300:1350], im[55:174, 1300:1350])
    assert np.array_equal(out[200:485, 1010:1170], im[200:485, 1010:1170])
    assert not np.array_equal(out[270:500, 875:955], im[270:500, 875:955])
