"""Small CPU fixtures for the optional indoor scene renderer."""

import shutil
import subprocess as sp

import pytest

np = pytest.importorskip("numpy")
cv2 = pytest.importorskip("cv2")
torch = pytest.importorskip("torch")
from scripts.scene import matched
from scripts.scene.matched import light, media, refine
from scripts.scene.matched.composite import Indoor, linear, luma, material, matte
from scripts.scene.matched.geometry import OVAL, Geometry, regions

H, W = 128, 192


@pytest.fixture(scope="module", autouse=True)
def cpu():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


def geom(count=3):
    face = np.full((count, 478, 2), [96, 64], np.float32)
    angles = np.arange(len(OVAL)) * 2 * np.pi / len(OVAL)
    face[:, OVAL] = np.stack(
        [96 + 36 * np.sin(angles), 64 - 50 * np.cos(angles)], axis=1
    )
    n = np.zeros((count, 16, 16, 3), np.float16)
    n[..., 2] = 1
    return Geometry(
        face, np.full((count, 2, 21, 2), np.nan), np.zeros((count, 2)), n, 32, 1
    )


def test_only_static_edges_temporally_smoothed():
    zero = torch.zeros(1, 1, H, W)
    one = zero + 1
    assert matte(zero, zero, one).max() == 0
    assert matte(zero, one, one).min() == 1
    assert 0.4 < matte(zero, one, zero).mean() < 0.6


def test_skin_spill_and_lighting_cap():
    raw = np.full((H, W, 3), [135, 105, 156], np.uint8)
    fg = matched.color(raw, "cpu")
    alpha = torch.ones_like(fg[:, :1])
    g = geom()
    m = regions(g, 0, fg, alpha)
    normal = g.surface(0, fg)
    src = linear(fg)
    e = light.Correction(torch.tensor(0.6)).apply(raw, fg, normal, m)
    assert e[0, 0, 40, 96] < src[0, 0, 40, 96]
    torch.testing.assert_close(luma(e), luma(src))
    env = torch.zeros(9)
    env[0] = 4
    correction = light.Correction(torch.tensor(0.6), env, torch.zeros(9), 0.0)
    for _ in range(2):
        shifted = correction.apply(raw, fg, normal, m)
        stops = (shifted / e).log2()
        assert 0.098 < stops.max() <= 0.10001
        assert stops.min() >= -0.10001
        torch.testing.assert_close(stops[:, 0], stops[:, 2])
        torch.testing.assert_close(shifted[:, :, 64, 96], src[:, :, 64, 96])


def test_material_response():
    fg = torch.tensor([0.27, 0.16, 0.16])[None, :, None, None].expand(1, 3, H, W)
    a = torch.ones_like(fg[:, :1])
    flat = torch.zeros_like(fg)
    shaded = material(fg, a, flat, flat, Indoor())
    assert shaded[:, 0].mean() < linear(fg)[:, 0].mean()
    overhead = flat.clone()
    overhead[:, 1] = 1
    lit = material(fg, a, overhead, flat, Indoor())
    assert lit[:, 2].mean() > shaded[:, 2].mean()


def test_bad_geometry():
    g = geom()
    with pytest.raises(ValueError, match="Insufficient"):
        g.validate(4)
    g.face[1] = np.nan
    with pytest.raises(ValueError, match="Missing face"):
        g.validate(3)


def test_panorama_and_fit(tmp_path):
    path = tmp_path / "room.hdr"
    assert cv2.imwrite(str(path), np.ones((32, 64, 3), np.float32))
    env = light.panorama(path, Indoor(), "cpu")
    assert abs(float(env[0]) - np.pi) < 0.01
    fg = torch.full((1, 3, H, W), 0.55)
    alpha = torch.ones_like(fg[:, :1])
    g = geom(25)
    with pytest.warns(UserWarning, match="Insufficient"):
        assert light.fit([(0, fg, alpha)], g, env) is None
    assert light.fit(((i, fg, alpha) for i in range(25)), g, env).env is not None
    if shutil.which("ffmpeg"):
        projected = media.project(path, (W, H), Indoor())
        assert projected.shape == (H, W, 3)
        assert projected[..., 0].mean() > projected[..., 2].mean()


def video(path, frames, fps=25):
    pix = "gray" if frames.ndim == 3 else "bgr24"
    sp.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-s",
            f"{W}x{H}",
            "-pix_fmt",
            pix,
            "-r",
            str(fps),
            "-i",
            "-",
            "-c:v",
            "ffv1",
            str(path),
        ],
        input=frames.tobytes(),
        check=True,
    )


@pytest.fixture
def inputs(tmp_path):
    if not all(shutil.which(x) for x in ("ffmpeg", "ffprobe")):
        pytest.skip("FFmpeg required")
    g = geom()
    np.savez(tmp_path / "t.npz", face=g.face, hand=g.hands, hconf=g.confidence, start=1)
    np.savez(tmp_path / "n.npz", n=g.normals, x0=32, size=H, start=1)
    a = np.zeros((4, H, W), np.uint8)
    a[:, :, 40:-40] = 255
    video(tmp_path / "a.mkv", a)
    fg = np.random.default_rng(3).integers(50, 230, (4, H, W, 3), dtype=np.uint8)
    video(tmp_path / "f.mkv", fg)
    bg = np.full_like(fg, 0)
    bg[1:] = np.array([40, 130, 210])[:, None, None, None]
    video(tmp_path / "bg.mkv", bg)
    return [str(tmp_path / p) for p in ("f.mkv", "a.mkv", "bg.mkv", "out.mp4")] + [
        "--tracks",
        str(tmp_path / "t.npz"),
        "--normals",
        str(tmp_path / "n.npz"),
        "--device",
        "cpu",
    ]


def test_locked_moving_room(inputs):
    args = matched.parse(inputs)
    stats = matched.render(args)
    assert stats["skin"] == "locked" and stats["opaque_face_pixels"] > 12000
    assert stats["changed_before_encoding"] == 0
    info = media.probe(args.out)
    assert int(info["nb_frames"]) == 3 and media.rate(info) == 25
    assert info["color_space"] == "bt709" and info["color_range"] == "tv"
    with media.decode(args.out, info, 0, 3) as frames:
        np.testing.assert_allclose(
            [frame[:, 5].mean() for frame in frames], [40, 130, 210], atol=5
        )


@pytest.mark.parametrize("fps,reason", [(24, "mismatch"), (25, "ended before")])
def test_bad_plate_keeps_previous_movie(inputs, tmp_path, fps, reason):
    args = matched.parse(inputs)
    args.background = tmp_path / "short.mkv"
    video(args.background, np.zeros((2, H, W, 3), np.uint8), fps)
    args.out.write_bytes(b"previous")
    with pytest.raises(ValueError, match=reason):
        matched.render(args)
    assert args.out.read_bytes() == b"previous"


def test_alignment(inputs):
    args = matched.parse(inputs)
    np.savez(args.normals, start=2)
    with pytest.raises(ValueError, match="start frames"):
        matched.render(args)
    with pytest.raises(SystemExit):
        matched.parse(inputs + ["--skin", "G10"])


def test_hand_tracks_expire_and_preserve_slots():
    from scripts.scene.matched.prepare import hands

    l = np.full((21, 2), 40.0)
    r = np.full((21, 2), 150.0)
    pts, conf = hands([[l, r], [r], [r, l + 4]] + [[]] * 12 + [[l, r]], W, 25)
    np.testing.assert_allclose(pts[1, 0], l + 2)
    assert 0 < conf[1, 0] < 1
    np.testing.assert_allclose(pts[2, 1], r)
    assert not conf[3:-1].any()


def test_protection_rejects_bad_pixels():
    fg = torch.full((1, 3, H, W), 0.45)
    a = torch.ones_like(fg[:, :1])
    m = regions(geom(), 0, fg, a)
    frame = torch.zeros((H, W, 3), dtype=torch.uint8)
    out = frame.clone()
    out[64, 96, 0] = 1
    with pytest.raises(ValueError, match="changed opaque face"):
        matched.verify(out, frame, m, a, 1)
    with pytest.raises(ValueError, match="Missing"):
        matched.verify(frame, frame, m, a * 0, 1)


@pytest.mark.parametrize("yaw", [0, 90, 132])
def test_light_and_projected_marker_agree(tmp_path, yaw):
    if not shutil.which("ffmpeg"):
        pytest.skip("FFmpeg required")
    from scripts.scene.matched.daylight import Daylight

    p = Indoor(yaw=yaw, pitch=0, hfov=80, vfov=50, balance=(1, 1, 1), defocus=0)
    rays, _ = light.directions_for(p, 256, 512, "cpu")
    image = np.full((256, 512, 3), 0.1, np.float32)
    target = torch.tensor([0.25, 0.18, -0.951])
    row, col = divmod(int((rays @ target).argmax()), 512)
    image[row - 3 : row + 4, col - 3 : col + 4] = 20
    image[row, col] = 100
    path = tmp_path / "marker.hdr"
    assert cv2.imwrite(str(path), image)
    pixel = media.project(path, (320, 180), p)
    v, u = np.where(pixel[..., 0] > 200)
    sun = Daylight.from_hdr(image, p, "cpu")
    x, y, z = sun.direction.tolist()
    assert x > 0 and y > 0 and z < 0
    assert u.mean() == pytest.approx(160 - 160 * x / z / np.tan(np.radians(40)), abs=2)
    assert v.mean() == pytest.approx(90 + 90 * y / z / np.tan(np.radians(25)), abs=2)
    # Highlight on the upper right of a sphere, for the same orientation as the plate.
    axis = torch.linspace(-1, 1, 101)
    ny, nx = torch.meshgrid(-axis, axis, indexing="ij")
    inside = 1 - nx.square() - ny.square()
    sphere = torch.stack((nx, ny, inside.clamp_min(0).sqrt()), dim=-1)
    lit = (sphere @ sun.direction).masked_fill(inside < 0, -1)
    top, right = divmod(int(lit.argmax()), 101)
    assert top < 50 and right > 50


def test_shade_and_rgb_bounce():
    from scripts.scene.matched.daylight import Daylight

    p = Indoor(yaw=0, pitch=0)
    image = np.full((64, 128, 3), 0.1, np.float32)
    image[32:] = [0.04, 0.16, 0.06]
    image[12, 22] = 300
    lit = Daylight.from_hdr(image, p, "cpu")
    shade = Daylight.from_hdr(image, p, "cpu", shade=True)
    bounce = Daylight.from_hdr(image, p, "cpu", shade=True, reflect=True)
    assert lit.skin[0] > shade.skin[0]
    torch.testing.assert_close(shade.skin, bounce.skin)
    fg = torch.full((1, 3, H, W), 0.18)
    g = geom()
    a = torch.ones_like(fg[:, :1])
    m = regions(g, 0, fg, a, fabric=True)
    normal = lit.direction[None, :, None, None].expand_as(fg)
    assert (
        material(fg, a, normal, fg, p, lit).mean()
        > material(fg, a, normal, fg, p, shade).mean()
    )
    reflected = bounce.reflect(fg, fg, g.surface(0, fg), a, m)
    assert reflected[0, 1, 122, 3] > reflected[0, 0, 122, 3] > fg[0, 0, 122, 3]
    torch.testing.assert_close(reflected[:, :, 64, 96], fg[:, :, 64, 96])
    torch.testing.assert_close(reflected[:, :, 122, 96], fg[:, :, 122, 96])
    torch.testing.assert_close(bounce.reflect(fg, fg, g.surface(0, fg), a * 0.5, m), fg)


def test_daylight_profile_guardrails(tmp_path):
    import json
    from pathlib import Path

    from scripts.scene.matched import daylight

    params = json.loads(
        (Path(matched.__file__).parents[1] / "profiles/trees.json").read_text()
    )
    scene = params.pop("daylight")
    p = Indoor(**params)
    daylight.check_camera(scene, p, (1920, 1080))
    with pytest.raises(ValueError, match="pose"):
        daylight.check_camera(dict(scene, plate_pose=[111, -1]), p, (1920, 1080))
    off_axis = json.loads(
        (
            Path(matched.__file__).parents[1] / "profiles/trees-eye-level.json"
        ).read_text()
    )
    crop = off_axis.pop("daylight")
    daylight.check_camera(crop, Indoor(**off_axis), (1920, 1080))
    assert scene["canvas"][1] / 2 - scene["crop"][1] == 540
    assert crop["canvas"][1] / 2 - crop["crop"][1] == 249
    with pytest.raises(ValueError, match="geometry"):
        daylight.check_camera(dict(scene, horizon=520), p, (1920, 1080))
    with pytest.raises(ValueError, match="projection"):
        daylight.check_camera(scene, p, (1280, 720))
    f = tmp_path / "wrong.png"
    f.write_bytes(b"wrong plate")
    with pytest.raises(ValueError, match="does not match"):
        daylight.check_file(f, scene["plate_sha256"])
    with pytest.raises(ValueError, match="sun"):
        daylight.Daylight.from_hdr(np.ones((32, 64, 3), np.float32), p, "cpu")


def test_cleanup_support_and_bounds():
    src = torch.tensor([0.4, 0.1, 0.3])[None, :, None, None].expand(1, 3, H, W)
    mask = torch.ones_like(src[:, :1])
    gain = mask * 0.6
    room = mask * 4
    room[..., : W // 2] *= -1
    for v in (mask, mask * 0):
        blue, green, stops = refine.source_fields(src, v, mask * 4, 0.6, room, 0, gain)
        assert stops.min().item() == pytest.approx(-0.14)
        assert stops.max().item() == pytest.approx(0.14)
        if v.any():
            assert 0.32 <= blue.min() and blue.max() < gain.min()
            assert 1 < green.min() and green.max() < 1.09
        else:
            torch.testing.assert_close(blue, gain)
            torch.testing.assert_close(green, mask)
    clean = refine.clean_fabric(src, mask, torch.zeros_like(src))
    torch.testing.assert_close(clean, src)  # saturated accessory
    cloth = src.clone()
    cloth[:, 0] = 0.12
    assert refine.clean_fabric(cloth, mask, torch.zeros_like(src))[:, 0].mean() < 0.12


def test_fractional_transition_and_missing_support():
    a = torch.zeros(1, 1, H, W)
    a[..., :96] = 1
    a[..., 96] = 0.42
    fg = torch.full((1, 3, H, W), 0.2)
    fg[:, 0, :, 96:] = 0.8
    layer = linear(fg)
    face = torch.ones_like(a)
    out, cov = refine.transition(fg, layer, a, a, a, face)
    assert out[0, 0, 64, 96] < layer[0, 0, 64, 96]
    assert 0 < cov[0, 0, 64, 96] < 1
    assert torch.equal(cov[..., :96], a[..., :96])
    assert torch.equal(out[..., :96], layer[..., :96])
    assert cov[..., 120:].max() == 0
    thin = a * 0.5
    out, cov = refine.transition(fg, layer, thin, thin, thin, face)
    assert torch.equal(out, layer) and torch.equal(cov, thin)


def test_shared_key_direction_and_feature_lock():
    raw = np.full((H, W, 3), [135, 105, 156], np.uint8)
    fg = matched.color(raw, "cpu")
    a = torch.ones_like(fg[:, :1])
    m = regions(geom(), 0, fg, a)
    normals = torch.zeros_like(fg)
    normals[:, 0] = 1
    normals[:, 0, :, : W // 2] = -1
    key = refine.incident(normals, a, torch.tensor([1.0, 0.0, 0.0]))
    assert key.min() >= -0.2 and key.max() <= 0.32
    assert key[..., 0].mean() < 0 < key[..., -1].mean()
    env = torch.zeros(9)
    env[0] = 4
    corr = light.Correction(torch.tensor(0.6), env, torch.zeros(9), 0.0, 0.8)
    for _ in range(2):
        out = corr.apply(raw, fg, normals, m, cleanup=True, shared=key)
        fixed = m.protected.expand_as(fg).bool()
        assert fixed.any() and torch.equal(out[fixed], linear(fg)[fixed])
        stops = (luma(out) / luma(linear(fg))).log2()
        assert -0.30001 <= stops.min() and 0.35 < stops.max() <= 0.36001
        assert stops[0, 0, 46, 79] < stops[0, 0, 46, 112]


def test_refinements_require_aligned_daylight(inputs):
    for mode in ("source", "edges", "shared"):
        args = matched.parse(inputs + ["--refine", mode])
        with pytest.raises(ValueError, match="Trees B"):
            matched.render(args)
