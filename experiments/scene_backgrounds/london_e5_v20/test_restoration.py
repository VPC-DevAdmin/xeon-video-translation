"""Run with the repository shared package on PYTHONPATH."""

import numpy as np
import pytest
import torch
from crop import SIDE, START, digest
from render import Treatment
from restore import V21, adaptive, combined, masks, texture
from scene_render.finish import Finish, Profile


def test_filter_precedes_speech_edit():
    finish = Finish(Profile(1, 0, 0), (64, 64), "cpu")
    assert finish.source_filter is None
    finish.source_filter = lambda i, x: torch.full_like(x, 0.7)
    rgb = np.zeros((64, 64, 3), np.uint8)
    tile = np.full((4, 16, 16), 255, np.uint8)
    result = finish.frame(
        rgb,
        np.full((64, 64, 1), 255, np.uint8),
        rgb,
        None,
        [((20, 20, 16, 16), tile)],
        START,
    )
    assert np.all(result[25, 25] > 250)
    assert np.all(abs(result[12, 12].astype(int) - 179) < 2)


def test_texture_excludes_exposure_and_protects_features():
    src = np.full((SIDE, SIDE, 3), 64, np.uint8)
    assert abs(texture(src, src + 12)).max() < 1e-4
    src[::2] += 128
    assert abs(texture(src, 255 - src)).max() <= 12
    face, skin, spatial = masks()
    assert (skin <= face).all() and skin.max() > 0.98
    assert not skin[175:232].any() and not skin[286:343, 145:267].any()
    gray = np.full((SIDE, SIDE), 64, np.uint8)
    detail = np.full_like(gray, 3, dtype="f")
    good = adaptive(gray, detail, [(gray, detail)] * 2, spatial)
    bad = adaptive(gray, detail, [(gray + 42, -detail)] * 2, spatial)
    assert bad.max() < good.max() * 0.1


def test_levels_and_stale_cache(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "cache" / f"{START}.npz"
    path.parent.mkdir()
    plane = np.full((SIDE, SIDE), 5, np.float32)
    np.savez(
        path,
        xy=[0, 0],
        delta=plane,
        adaptive=0.3 * plane,
        rgb=np.full((SIDE, SIDE, 3), 255, np.uint8),
    )
    audit = {"cache": [digest(path)]}
    for name, expected in zip(
        ["V20A", "V20B", "V20C", "V20D", "V20E"], [1, 2, 3, 1.5, 255]
    ):
        apply = Treatment(name, audit, "cpu")
        src = torch.zeros(3, SIDE, SIDE)
        assert (apply(START, src)[:, 144, 201] * 255).mean().item() == pytest.approx(
            expected
        )
    path.write_bytes(b"bad")
    with pytest.raises(ValueError, match="Stale"):
        apply(START, src)


def test_v21_preserves_c_on_still_skin_and_attenuates_motion():
    _, skin, _ = masks()
    detail = np.full_like(skin, 4)
    stable = combined(detail, np.ones_like(skin), detail, skin)
    assert stable[144, 201] == pytest.approx(4 * 0.60)
    assert stable[260, 264] == pytest.approx(4 * 0.60)
    assert stable[355, 204] == pytest.approx(4 * 0.35 * skin[355, 204])
    assert not stable[175:232].any()
    assert not stable[286:343, 145:267].any()
    protected = combined(detail, np.full_like(skin, 0.4), detail / 2, skin)
    np.testing.assert_allclose(protected, stable * 0.2, atol=1e-6)
    assert not combined(detail, np.zeros_like(skin), detail, skin).any()


def test_v21_filter_and_settings(tmp_path, monkeypatch):
    import render

    monkeypatch.setattr(render, "WEIGHTS", {"V21": "combined"})
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "cache" / f"{START}.npz"
    path.parent.mkdir()
    delta = np.full((SIDE, SIDE), 3, np.float32)
    np.savez(path, xy=[0, 0], combined=delta, delta=-delta)
    audit = {"cache": [digest(path)], "combined_settings": V21}
    apply = Treatment("V21", audit, "cpu")
    src = torch.full((3, SIDE, SIDE), 0.5)
    assert apply(START, src)[0, 140, 210].item() == pytest.approx(0.5 + 3 / 255)
    with pytest.raises(ValueError, match="Stale V21"):
        Treatment("V21", dict(audit, combined_settings={}), "cpu")
