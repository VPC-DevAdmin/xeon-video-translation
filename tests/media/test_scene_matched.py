"""Small CPU fixtures for the optional indoor scene renderer."""

import shutil
import subprocess as sp

import pytest

np = pytest.importorskip("numpy")
cv2 = pytest.importorskip("cv2")
torch = pytest.importorskip("torch")
from scripts.scene import matched
from scripts.scene.matched import light, media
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
