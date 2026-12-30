"""Original framing and finite, deterministic animation regression checks."""

import json
import shutil
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
cv2 = pytest.importorskip("cv2")
pytest.importorskip("torch")
from scripts.scene import matched
from scripts.scene.matched import ambient, optics


@pytest.mark.parametrize("option", ["--ambient", "--focus-only"])
def test_activity_requires_original_framing(option):
    with pytest.raises(SystemExit):
        matched.parse(
            ["src.mp4", "mask.mkv", "bg.png", "out.mp4", "--tracks", "g.npz", option]
        )


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="requires FFmpeg")
def test_focus_preserves_full_extent(tmp_path):
    src = tmp_path / "source.png"
    depth = tmp_path / "depth.npz"
    sharp = np.zeros((90, 160, 3), np.uint8)
    sharp[9:14, 82:87, 1] = 200
    cv2.imwrite(str(src), sharp)
    h = optics.digest(src)
    scene = {
        "source_sha256": h,
        "framing": {"anchor": 0.5, "max_top": 27, "horizon": 45, "target": 20},
    }
    np.savez(depth, source_sha256=h, near=np.ones((90, 160)))
    out, state = optics.prepare((src, depth), scene, (160, 90), 3, focus_only=True)
    assert state["zoom"] == 1 and state["top"] == 0 and state["horizon"] == 45
    assert out[11, 84, 1] > 180
    cropped, _ = optics.prepare((src, depth), scene, (160, 90), 3)
    assert not cropped.any()


def test_wrong_background_rejected():
    with pytest.raises(ValueError, match="original"):
        ambient.Ambient(
            np.zeros((1080, 1920, 3), np.uint8),
            {"scene": "fuji", "source_sha256": "invalid"},
        )


@pytest.mark.parametrize("name", ["london", "fuji", "canyon"])
def test_continuity_and_locked_landmarks(name):
    profile = (
        Path(matched.__file__).parents[1] / "profiles" / "locations" / f"{name}.json"
    )
    scene = json.loads(profile.read_text())["daylight"]
    src = np.full((1080, 1920, 3), 164, np.uint8)
    renderer = ambient.Ambient(src, scene)
    start = renderer.frame(0)
    assert np.array_equal(start, renderer.frame(60))
    assert not np.array_equal(start, renderer.frame(4))
    # Upper walkway of Tower Bridge, Fuji summit and canyon skyline.
    y = {"london": 240, "fuji": 320, "canyon": 292}[name]
    assert np.all(start[y : y + 4, 410:730] == 164)
    assert np.all(src == 164)
    # No jump where the time base rolls over.
    before = cv2.absdiff(start, renderer.frame(60 - 1 / 25)).mean()
    after = cv2.absdiff(start, renderer.frame(1 / 25)).mean()
    assert before < 2 * after + 0.005
