"""G10 experiments on generated outdoor backgrounds."""

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")
from scripts.scene import matched
from scripts.scene.matched import estimate, optics, refine
from scripts.scene.matched.composite import Indoor
from scripts.scene.matched.depth_map import digest


def test_selective_residual_only():
    src = torch.full((1, 3, 48, 96), 0.2)
    src[:, 2] = 0.38
    src[:, :1, :, :48] = 0.1
    valid = torch.ones_like(src[:, :1])
    base = valid * 0.9
    room = torch.zeros_like(valid)
    room[..., 50:] = 0.6
    blue, green, shading = refine.selective_delight(
        src, valid, 0.55, base, valid, room * 0, room, 0
    )
    assert torch.equal(blue[..., :26], base[..., :26])
    assert blue[0, 0, 24, 70] < 0.8 and green[0, 0, 24, 70] > 1
    assert not shading[..., :48].any() and shading.min().item() == pytest.approx(-0.14)
    clean, g, _ = refine.selective_delight(
        src, 0 * valid, 0.55, base, valid, room * 0, room, 0
    )
    assert torch.equal(clean, base) and torch.equal(g, valid)


def test_delight_requires_shared():
    with pytest.raises(SystemExit):
        matched.parse(
            [
                "src.mp4",
                "mask.mkv",
                "bg.png",
                "out.mp4",
                "--tracks",
                "t.npz",
                "--delight",
            ]
        )


def test_estimate_follows_plate_and_bounds_bounce():
    profile = Indoor()
    scene = np.full((54, 96, 3), 140, np.uint8)
    scene[:32, :36] = [245, 215, 190]
    scene[34:] = [60, 85, 170]
    left, rim, key = estimate.estimate(scene, profile, "cpu", True)
    right, plain, _ = estimate.estimate(scene[:, ::-1].copy(), profile, "cpu", False)
    assert left.direction[0] < 0 < right.direction[0]
    assert 0 < key.key < 1 and rim.strength > 0 and plain.strength == 0
    assert (
        rim.bounce[0, 0] > 0 and rim.bounce[1, 2] > 0 and rim.bounce.abs().max() < 0.18
    )
    assert torch.isfinite(left.skin).all()
    with pytest.raises(ValueError, match="dark"):
        estimate.estimate(scene * 0, profile, "cpu", True)


def test_achromatic_plate_and_no_rim():
    src = np.full((54, 96, 3), 120, np.uint8)
    sun, finish, _ = estimate.estimate(src, Indoor(), "cpu", False)
    assert abs(float(sun.direction[0])) < 1e-5
    assert float(finish.bounce.abs().max()) < 1e-5
    assert not finish.strength


def test_framing_respects_landmark():
    _, zoom, y = optics.framing((1920, 1080), 292, 249, 110, 0.5)
    assert zoom > 1 and y == pytest.approx(249, abs=1)
    top, zoom, y = optics.framing((1920, 1080), 566, 249, 108, 0.5)
    assert top == 108 and 249 < y < 566
    with pytest.raises(ValueError):
        optics.framing((1920, 1080), 566, 1080, 108, 0.5)


def test_focus_near_sharper_and_flat_color_constant():
    pattern = np.full((96, 160, 3), 110, np.uint8)
    near = np.zeros((96, 160), np.float32)
    near[:, 80:] = 1
    assert np.array_equal(optics.focus(pattern, near, 3), pattern)
    pattern[:, ::4] = 235
    out = optics.focus(pattern, near, 3)
    assert out[:, 100:145].std() > out[:, 15:60].std() + 5


def test_depth_rejects_unrelated_source(tmp_path):
    src = tmp_path / "sharp.png"
    src.write_bytes(b"not a matching file")
    cache = tmp_path / "cache.npz"
    np.savez(cache, near=np.ones((4, 4)), source_sha256="wrong")
    with pytest.raises(ValueError, match="Depth belongs"):
        optics.prepare((src, cache), {"source_sha256": digest(src)}, (1920, 1080), 3)


def test_estimation_requires_explicit_alternative_to_hdr():
    args = [
        "src.mp4",
        "mask.mkv",
        "b.png",
        "out.mp4",
        "--tracks",
        "g.npz",
        "--estimate-light",
        "--refine",
        "shared",
        "--skin",
        "G10",
    ]
    assert matched.parse(args).lighting is None
    with pytest.raises(SystemExit):
        matched.parse(args + ["--lighting", "environment.hdr"])
