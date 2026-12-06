"""Close-up faces: the crop may extend past the frame and is mirror padded."""
import importlib.util
from pathlib import Path
import numpy as np
import pytest

torch = pytest.importorskip("torch")
APP = Path(__file__).resolve().parents[1] / "app"


def load(name):
    spec = importlib.util.spec_from_file_location(f"tbdub_{name}", APP / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


tensors, geometry = load("tensors"), load("geometry")


def tracks(eye_distance, cx, cy, frames=50):
    d = eye_distance
    face = [[cx - d/2, cy], [cx + d/2, cy], [cx, cy + .6*d], [cx - .35*d, cy + 1.1*d], [cx + .35*d, cy + 1.1*d]]
    return {"fps": 25, "frames": frames, "people": [{"id": 0, "presence": 1.0}],
            "landmarks": np.tile(np.array(face, float), (1, frames, 1, 1)), "visible": np.ones((1, frames))}


def test_ordinary_framing_keeps_an_in_frame_crop():
    (x, y, size), identity, presence = geometry.select_roi(tracks(80, 960, 500), None, 0, 50, 1920, 1080)
    assert size == 480 and 0 <= x and x + size <= 1920 and 0 <= y and y + size <= 1080


def test_phone_selfie_gets_a_crop_wider_than_the_frame_centred_on_the_face():
    (x, y, size), _, _ = geometry.select_roi(tracks(300, 540, 800), None, 0, 50, 1080, 1920)
    assert size == 1200 and x < 0 and x + size > 1080 and abs(x + size/2 - 540) <= 1
    assert 0 <= y and y + size <= 1920                     # the tall axis still fits


def test_a_face_filling_the_frame_is_still_refused():
    with pytest.raises(ValueError, match="too close"):
        geometry.select_roi(tracks(600, 540, 800), None, 0, 50, 1080, 1920)


def test_padded_crop_mirrors_the_edge_and_composite_writes_only_inside_the_frame():
    torch.manual_seed(0)
    source = torch.randint(0, 256, (2, 3, 300, 200), dtype=torch.uint8)
    generated = torch.randint(0, 256, (2, 3, 512, 512), dtype=torch.uint8)
    inside = [20, 60, 160]
    assert torch.equal(tensors.crop_square(source, inside), source[:, :, 60:220, 20:180])
    roi = [-40, 60, 280]                                   # wider than the 200 px frame, taller than what is left
    crop = tensors.crop_square(source, roi)
    assert crop.shape[-2:] == (280, 280)
    assert torch.equal(crop[:, :, :240, 40:240].byte(), source[:, :, 60:300, :])
    assert torch.equal(crop[:, :, :240, 39].byte(), source[:, :, 60:300, 1])       # mirrored, not smeared
    output = tensors.composite(source, generated, roi)
    assert output.shape == source.shape and torch.equal(output[:, :, :60], source[:, :, :60])
    assert not torch.equal(output[:, :, 150, 0], source[:, :, 150, 0])             # the frame edge is rendered
    patched = tensors.copy_face_patch(source, source.flip(0), roi)
    assert torch.equal(patched[:, :, 60:], source.flip(0)[:, :, 60:]) and torch.equal(patched[:, :, :60], source[:, :, :60])


def test_closeup_paste_keeps_upper_face_pixels():
    import torch
    from app.tensors import composite
    from app.geometry import lower_face
    tracks = {'frames': 2, 'fps': 25,
              'landmarks': [[[[400., 800.], [700., 800.], [550., 1010.]]] * 2],
              'visible': [[1., 1.]]}
    discs = lower_face(tracks, 0, 0, 2)
    assert discs[0][0] == 550 and abs(discs[0][1] - 1190) < 1e-6 and abs(discs[0][2] - 330) < 1e-6
    source = torch.full((2, 3, 1920, 1080), 200, dtype=torch.uint8)
    generated = torch.zeros((2, 3, 512, 512), dtype=torch.uint8)
    out = composite(source, generated, [-350, 70, 1800], lower_face=discs)
    assert int(out[0, 0, 800, 400]) == 200          # eye: untouched source
    assert int(out[0, 0, 300, 540]) == 200          # hair/forehead: untouched
    assert int(out[0, 0, 1190, 550]) == 0           # mouth: the render
    assert 0 < int(out[0, 0, 1190 - 290, 550]) < 200  # soft rim
    whole = composite(source, generated, [-350, 70, 1800])
    assert int(whole[0, 0, 800, 400]) == 0          # previous behaviour without the disc


def test_large_faces_are_framed_tighter_than_small_ones():
    def tracks(distance):
        eyes = [[500. - distance / 2, 700.], [500. + distance / 2, 700.], [500., 700. + .7 * distance]]
        return {'frames': 4, 'fps': 25, 'people': [{'id': 0, 'presence': 1.}],
                'landmarks': [[eyes] * 4], 'visible': [[1.] * 4]}
    size = lambda d: geometry.select_roi(tracks(d), None, 0, 4, 1080, 1920)[0][2]
    assert size(60) == 360       # small face: accepted six-eye framing
    assert size(100) == 512      # would upscale at six: held at the render size
    assert size(290) == 1160     # close-up: four eye distances


def test_restored_detail_keeps_the_renders_coarse_image():
    import torch
    import torch.nn.functional as F
    add_restored_detail = tensors.add_restored_detail
    torch.manual_seed(0)
    render = torch.rand(2, 3, 64, 64).mul(255).byte()
    # A restorer that brightens everything and adds fine texture.
    restored = (F.interpolate(render.float(), size=(128, 128), mode="bicubic") + 30
                + torch.randn(2, 3, 128, 128) * 20).clamp(0, 255).byte()
    out = add_restored_detail(render, restored, coarse=8)
    assert out.shape == restored.shape and out.dtype == torch.uint8
    coarse = lambda image: F.interpolate(image.float(), size=(16, 16), mode="area")
    enlarged = F.interpolate(render.float(), size=(128, 128), mode="bicubic").clamp(0, 255)
    # Brightness shift from the restorer is rejected; its texture is kept.
    assert (coarse(out) - coarse(enlarged)).abs().mean() < 3
    assert (out.float() - enlarged).abs().mean() > 5
    assert torch.equal(add_restored_detail(render, restored, strength=0.0), enlarged.round().byte())


def test_disc_keeps_covering_mouth_and_jaw_in_profile():
    # Tracker points from a real two-person clip: frontal, then turned to profile.
    frontal = [[339, 181], [413, 190], [370, 240]]
    profile = [[431, 194], [476, 190], [469, 244]]
    tracks = {"frames": 10, "landmarks": [[frontal] * 5 + [profile] * 5], "visible": [[1] * 10]}
    discs = geometry.lower_face(tracks, 0, 0, 10)
    (fx, fy, fr), (px, py, pr) = discs[0], discs[9]
    assert abs(fr - 1.1 * 74.7) < 3
    assert abs(pr - fr) < 6                      # was 50 px: the disc shrank onto the nose tip
    assert abs(px - 453.5) < 20 and 85 < py - 192 < 110   # below the eyes, over mouth and jaw


def test_mouth_interior_is_kept_as_rendered():
    import torch
    render = torch.full((1, 3, 512, 512), 150, dtype=torch.uint8)
    # Disc centred at (256, 300) with radius 1.1 * 80: the mouth sits near y = 276.
    disc = [[256., 300., 88.]]
    render[:, :, 268:284, 226:286] = 20            # the dark opening
    render[:, :, 400:440, 100:160] = 20            # something dark outside the mouth (collar shadow)
    mask = tensors.mouth_interior_mask(render, disc, [0, 0, 512])
    assert mask.shape == (1, 1, 512, 512)
    assert mask[0, 0, 276, 256] > .99 and mask[0, 0, 262, 256] > .5   # opening and the teeth above it
    assert mask[0, 0, 420, 130] == 0 and mask[0, 0, 120, 256] == 0
    restored = torch.randint(0, 255, (1, 3, 1024, 1024), dtype=torch.uint8)
    out = tensors.add_restored_detail(render, restored, protect=mask)
    plain = tensors.add_restored_detail(render, restored, strength=0.0)
    assert torch.equal(out[:, :, 548:556, 500:524], plain[:, :, 548:556, 500:524])
    assert not torch.equal(out[:, :, 200:260, 200:260], plain[:, :, 200:260, 200:260])
    assert tensors.mouth_interior_mask(render, [[0., 0., 0.]], [0, 0, 512]).max() == 0
