"""Regressions for the opt-in shared lighting refinements."""

import json
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")
from scripts.scene import matched
from scripts.scene.matched import daylight, light, response
from scripts.scene.matched.composite import Indoor, linear, luma
from scripts.scene.matched.geometry import Masks


@pytest.fixture(scope="module", autouse=True)
def cpu_threads():
    prev = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(prev)


def test_directional_rim_stays_inside_eligible_contour():
    alpha = torch.zeros(1, 1, 96, 160)
    alpha[:, :, :, 32:128] = 1
    body = torch.full((1, 3, 96, 160), 0.05)
    n = torch.zeros_like(body)
    n[:, 2] = 1
    eligible = torch.ones_like(alpha)
    eligible[:, :, :20] = 0
    r = response.Response(
        torch.tensor([0.6, 0.0, -0.8]),
        torch.tensor([0.1, 0.5, 1.0]),
        torch.zeros(9, 3),
        0.08,
    )
    d = r.rim(body, alpha, n, eligible) - body
    assert not d[:, :, :20].any()
    assert not d[:, :, :, :85].any() and not d[:, :, :, 128:].any()
    assert d[0, 2, 45, 127] > d[0, 1, 45, 127] > d[0, 0, 45, 127] > 0
    r.direction[0] *= -1
    rev = r.rim(body, alpha, n, eligible) - body
    torch.testing.assert_close(d, rev.flip(-1), rtol=1e-4, atol=1e-6)


def test_diffuse_chroma_preserves_luminance_and_exclusions():
    image = np.full((48, 96, 3), [0.15, 0.35, 0.8], np.float32)
    p = Indoor(yaw=0, pitch=0, balance=(1.0, 1.0, 1.0))
    r = response.Response.from_hdr(image, p, torch.tensor([0.0, 0.0, 1.0]))
    assert r.strength == 0
    raw = np.full((96, 128, 3), [115, 120, 160], np.uint8)
    fg = matched.color(raw, "cpu")
    normal = torch.zeros_like(fg)
    normal[:, 2] = 1
    m = torch.ones_like(fg[:, :1])
    z = torch.zeros_like(m)
    fixed = z.clone()
    fixed[:, :, 40:60, 50:80] = 1
    masks = Masks(m, z, m, m, m, m, fixed)
    env = torch.zeros(9)
    env[0] = 1.0

    def apply(tint):
        c = light.Correction(torch.tensor(0.7), env, torch.zeros(9), 0.0, 0.0)
        return c.apply(raw, fg, normal, masks, cleanup=True, shared=z, tint=tint)

    before, after = apply(None), apply(r)
    torch.testing.assert_close(luma(after), luma(before), atol=1e-6, rtol=1e-5)
    assert after[0, 2, 10, 10] > before[0, 2, 10, 10]
    assert after[0, 0, 10, 10] < before[0, 0, 10, 10]
    assert torch.equal(after[:, :, 40:60, 50:80], linear(fg)[:, :, 40:60, 50:80])
    white = response.Response.from_hdr(np.ones_like(image), p, r.direction)
    torch.testing.assert_close(apply(white), before, rtol=1e-5, atol=1e-6)


def test_restaurant_light_combines_sources():
    p = Indoor(yaw=0, pitch=0)
    im = np.ones((32, 64, 3), np.float32)
    with pytest.raises(ValueError, match="stable indoor"):
        daylight.Restaurant.from_panorama(im, p, "cpu")
    im[5:13, 12:22] = 80
    im[8, 45] = 100
    room = daylight.Restaurant.from_panorama(im, p, "cpu")
    assert room.direction[0] > 0 and room.direction[1] > 0
    assert room.direction.norm().item() == pytest.approx(1.0)


@pytest.mark.parametrize("name", ["sunset", "indoor", "trees"])
def test_cameras(name):
    folder = Path(matched.__file__).parents[1] / "profiles"
    for suffix in ("", "-eye-level"):
        conf = json.loads((folder / (name + suffix + ".json")).read_text())
        scene = conf.pop("daylight")
        p = Indoor(**conf)
        daylight.check_camera(scene, p, (1920, 1080))
        with pytest.raises(ValueError):
            daylight.check_camera(
                scene, Indoor(**dict(conf, yaw=p.yaw + 3)), (1920, 1080)
            )
        if suffix:
            assert scene["canvas"][1] / 2 - scene["crop"][1] == 249
            assert p.pitch == 0
