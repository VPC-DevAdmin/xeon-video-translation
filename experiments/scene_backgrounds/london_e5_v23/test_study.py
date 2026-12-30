"""CPU-only checks with synthetic fixtures."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.extend([str(ROOT / "london_e5_v22"), str(ROOT / "london_e5_v20")])
from environment import Sheltered, skyline
from scene_render.finish import Profile
from treatment import OPTIONS, Study, attenuate, sky_change


def test_restore_residual_is_bounded_and_excludes_unedited_pixels():
    clean = torch.full((3, 416, 416), 0.3)
    edited = clean.clone()
    edited[:, 112:148] += 0.1
    edited[:, 345:367] += 0.1
    result = attenuate(clean, edited)
    assert torch.equal(result[:, 175:335], clean[:, 175:335])
    assert result[0, 130, 30].item() == pytest.approx(0.37)
    assert result[0, 350, 30].item() == pytest.approx(0.3 + 0.1 * 0.22 / 0.35)
    assert (result <= edited).all() and (result >= clean).all()


def test_grain_changes_plate_only():
    s = Study(Profile(1, 0, 0), (128, 128), "cpu")
    s.flags = "ABCDP"
    g = torch.Generator().manual_seed(32)
    noise = torch.randn((1, 128, 128), generator=g).expand(3, -1, -1)
    a = torch.ones((1, 40, 40))
    s.options = ""
    control = s.finish_noise(noise, a, 64, 64)
    s.options = "E"
    n = s.finish_noise(noise, a, 64, 64)
    assert torch.equal(n[:, 64:104, 64:104], control[:, 64:104, 64:104])
    assert n[:, :60].std().item() == pytest.approx(1.8, abs=0.08)
    assert 0.30 < (n[0, 1:60, :-1] * n[0, 1:60, 1:]).mean() / n[0, 1:60].var() < 0.45


def test_drift_and_lighting_stay_bounded():
    s = Study(Profile(1, 0, 0), (32, 64), "cpu")
    s.options = OPTIONS["V23Mix"]
    frame = torch.ones(3, 32, 64)
    assert s.expose_frame(frame, 437) is frame
    s.options = "F"
    assert s.expose_frame(frame, 437 + 305).min() > 0.90
    assert sky_change(0) == 0 and sky_change(12.3) == pytest.approx(1)
    assert 0.25 < sky_change(15) < 0.5


def test_geometry_contains_gaps_between_spires():
    a = skyline(np.full((1080, 1920, 3), 236, np.uint8))
    assert a[226, 276 - 192] > 0.95 and a[240, 295 - 192] < 0.05
    assert a[212, 605 - 192] > 0.95 and a[220, 636 - 192] < 0.05
    assert a[333, 489 - 192] < 0.1 and a[400, 489 - 192] > 0.95


def test_pigeon_clock():
    cast = Sheltered()
    for q in range(360):
        seq = list(cast.cues(q))
        assert {j for j, _, _ in seq} == ({0, 1, 3} if q <= 210 else {1, 3})
        for j, mark, (take, i, _) in seq:
            if j:
                assert not take.startswith("fly")
                assert 0 <= i < (64 if take.startswith("walk") else 48)
            elif q >= 185:
                assert (take, i, mark[-1]) == ("fly0", 8 + q - 185, 185)


def test_continuous_two_way_travel_and_occlusions():
    from bridge import CARS, deck, visible

    t = np.arange(360) / 24
    for car in CARS:
        x = np.array([car.position(q) for q in t])
        speed = np.diff(x) * np.sign(car.speed)
        assert min(speed) > 0.95 and max(speed) < 1.61
        assert np.ptp(speed) > 0.08
    for k in (0, 2):
        x = np.array([CARS[k].position(q) for q in t])
        assert np.count_nonzero((298 < x) & (x < 329) & visible(x)) >= 16
        assert np.count_nonzero((661 < x) & (x < 679) & visible(x)) >= 10
    assert not visible(np.arange(570, 661)).any()
    assert not visible(680)
    assert np.all(np.diff(deck(np.arange(299, 757))) < 0)


def test_three_leaf_paths():
    from fall import FALLS

    for j, leaf in enumerate(FALLS):
        xy = np.array(
            [
                leaf.pose(t)[:2]
                for t in np.linspace(leaf.start, leaf.start + leaf.duration, 101)
            ]
        )
        assert xy[0, 1] < -40 and xy[-1, 1] > 1120
        assert np.diff(xy[:, 1]).min() > 0
        assert xy[:, 0].max() < (700 if j < 2 else 1100)
    x, y, _, roll = FALLS[2].pose(12)
    assert 980 < x < 1020 and 815 < y < 870 and abs(np.cos(roll)) > 0.5
