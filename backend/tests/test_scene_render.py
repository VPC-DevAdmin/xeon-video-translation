"""Exercise real FFmpeg publication with only the speech and TTS models stubbed."""

import json
import shutil
import subprocess
from contextlib import nullcontext

import numpy as np
import pytest
import torch
from scene_render.finish import Finish, Profile, apply_tile
from scene_render.media import reader
from scene_render.prepare import digest, prepare
from scene_render.session import Session

from app.config import settings
from app.options import JobOptions
from app.pipeline import delivery_visual, render_review, streaming, watermark
from app.pipeline._lipsync import tbdub_client
from app.pipeline.delivery_review import video_packets


def ff(*args):
    subprocess.run(["ffmpeg", "-v", "error", "-y", *args], check=True)


@pytest.fixture
def scene(tmp_path):
    asset = tmp_path / "London"
    asset.mkdir()
    src = tmp_path / "input.mp4"
    ff("-f", "lavfi", "-i", "color=red:s=160x96:r=60:d=1", "-c:v", "libx264", src)
    ff("-f", "lavfi", "-i", "color=blue:s=160x96:r=25:d=1", "-c:v", "libx264", asset / "plate.mp4")
    alpha = tmp_path / "mask.mkv"
    ff(
        "-f",
        "lavfi",
        "-i",
        "color=black:s=160x96:r=25:d=1",
        "-vf",
        "drawbox=x=40:y=10:w=80:h=86:color=white:t=fill,format=gray",
        "-c:v",
        "ffv1",
        alpha,
    )
    (asset / "scene.json").write_text(json.dumps({"scale": 0.85, "x": 12, "y": 14, "grain": 0.2}))
    prepare(tmp_path, src, alpha)
    return src


def test_bad_asset_or_timeline_fails_closed(scene, tmp_path):
    with pytest.raises(ValueError):
        JobOptions(scene_id="../London")
    with Session(tmp_path, "London", scene) as s:
        with pytest.raises(ValueError, match="Expected scene frame"):
            s.render(tmp_path / "bad.mp4", 1, 5)
        edits = tmp_path / "bad.npz"
        np.savez(edits, start=2, version=1, rectangles=np.array([[0, 0, 2, 2]]))
        with pytest.raises(ValueError, match="shifted"):
            s.render(tmp_path / "bad.mp4", 0, 1, edits=[edits])
    (tmp_path / "sources" / digest(scene) / "alpha.mkv").write_bytes(b"stale")
    with pytest.raises(ValueError, match="do not match"):
        Session(tmp_path, "London", scene)


def test_scene_stream_and_mux(scene, tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "enable_watermark", False)
    monkeypatch.setattr(settings, "device", "cpu")
    monkeypatch.setattr(settings, "video_encoder", "libx264")
    monkeypatch.setattr(settings, "stream_span_pad_seconds", 0.0)
    monkeypatch.setattr(settings, "scene_root", tmp_path)
    monkeypatch.setattr(tbdub_client, "renderer_session", nullcontext)
    monkeypatch.setattr(tbdub_client, "worker_count", lambda: 1)
    audio = tmp_path / "audio.wav"
    ff("-f", "lavfi", "-i", "sine=frequency=330:sample_rate=24000:duration=1", audio)

    def synth(span, translation, transcript, reference, out, *args, **kwargs):
        out.with_name(out.stem + "-raw.timing.json").write_text("[]")
        streaming._cut_audio(audio, span.start, span.seconds, out)
        return out

    monkeypatch.setattr(streaming, "synthesize_span", synth)
    calls = []

    def dub(backend, source, sound, out, quality_overrides):
        assert quality_overrides["export_speech_patch"]
        calls.append(out)
        shutil.copyfile(source, out)
        patch = out.with_suffix(".speech.npz")
        tile = np.zeros((4, 14, 24), np.uint8)
        tile[[1, 3]] = 255
        np.savez(
            patch,
            start=5,
            version=1,
            rectangles=np.array([[68, 40, 24, 14]] * 15),
            **{str(i): tile for i in range(15)},
        )
        out.with_suffix(".quality.json").write_text(
            json.dumps(
                {
                    "speech_patch": {"sha256": digest(patch)},
                    "roi": [40, 10, 60],
                    "audit_available": True,
                    "frames": 15,
                    "output_start_frame": 0,
                    "output_end_frame": 15,
                }
            )
        )

    monkeypatch.setattr(streaming.lipsync, "run", dub)

    def run():
        job = streaming.StreamJob(
            tmp_path,
            scene,
            {"segments": []},
            {"segments": [{"start": 0.2, "end": 0.8}]},
            backend="tbdub",
            steps=2,
            tts_backend=None,
            options={"scene_id": "London"},
            emit=lambda *_: None,
        )
        return job.run(audio, audio)

    result = run()
    assert result["pieces"] == 3 and result["scene_id"] == "London"
    assert [r["start"] for r in json.loads((tmp_path / "scene.json").read_text())["windows"]] == [
        0,
        5,
        20,
    ]
    master = tmp_path / "lipsynced.mp4"
    final = tmp_path / "final.mp4"
    watermark.mux_and_watermark(
        video_path=master,
        audio_path=tmp_path / "translated_audio.wav",
        output_path=final,
        scene_finished=True,
    )
    assert video_packets(final)["frames"] == 25
    assert len(list(tmp_path.glob("stream-*.ts"))) == 3
    with reader(final) as read:
        for i in range(25):
            frame = read()
            assert frame[32, 5, 2] > 220
            assert frame[35, 75, 0] > 220
            assert frame[53, 80, int(5 <= i < 20)] > 220
    run()
    assert len(calls) == 1
    next((tmp_path / "stream-pieces").glob("part-*.speech.npz")).write_bytes(b"bad")
    run()
    assert len(calls) == 2


def test_patch_is_local_and_whole_camera_finish_repeatable():
    image = torch.ones(3, 48, 64)
    patch = np.zeros((4, 4, 6), np.uint8)
    patch[3] = 255
    apply_tile(image, (20, 20, 6, 4), patch)
    assert (image == 0).sum() == 3 * 4 * 6
    src = np.full((48, 64, 3), 125, np.uint8)
    mask = np.full((48, 64, 1), 255, np.uint8)
    finish = Finish(Profile(0.85, 2, 7, grain=0.7), (48, 64), "cpu")

    def render(i):
        return finish.frame(src, mask, src, None, [], i)

    assert np.array_equal(render(10), render(10))
    assert not np.array_equal(render(10), render(11))


def test_retake_keeps_matching_sidecar(tmp_path):
    out = tmp_path / "window.mp4"

    def trial(backend, source, audio, path, quality_overrides):
        win = path != out
        path.write_bytes(b"selected" if win else b"old")
        path.with_suffix(".speech.npz").write_bytes(path.read_bytes())
        path.with_suffix(".quality.json").write_text(
            json.dumps(
                {
                    "audit_available": True,
                    "temporal_diagnostics": {"review_frames": [] if win else [1, 2, 3]},
                }
            )
        )

    render_review.render(
        trial, "tbdub", None, None, out, {"export_speech_patch": True}, quality=True
    )
    assert out.read_bytes() == out.with_suffix(".speech.npz").read_bytes() == b"selected"


def test_mapped_review_crop():
    windows = [{"roi": [800, 120, 400], "frame_rois": [[810, 130, 400]]}]
    delivery_visual.place_windows(windows, {"x": 550, "y": 162, "scale": 0.85})
    assert windows[0]["roi"] == [1230, 264, 340]
    assert windows[0]["frame_rois"] == [[1238, 272, 340]]


def test_scene_badge_survives_stream_copy(scene, tmp_path):
    if "drawtext" not in subprocess.check_output(
        ["ffmpeg", "-filters"], stderr=subprocess.DEVNULL, text=True
    ):
        pytest.skip("FFmpeg build has no drawtext")
    master = tmp_path / "badge.mp4"
    with Session(tmp_path, "London", scene) as session:
        session.render(master, 0, 25, watermark=watermark._drawtext_filter("AI"))
    audio = tmp_path / "sound.wav"
    ff("-f", "lavfi", "-i", "sine=frequency=400:duration=1", audio)
    out = tmp_path / "badge-audio.mp4"
    result = watermark.mux_and_watermark(
        video_path=master, audio_path=audio, output_path=out, watermark=True, scene_finished=True
    )

    def payload(path):
        return subprocess.check_output(
            [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                str(path),
                "-map",
                "0:v",
                "-c:v",
                "copy",
                "-f",
                "hash",
                "-",
            ]
        )

    assert result.watermark and payload(master) == payload(out)
    with reader(out) as read:
        assert (read().min(2) > 200).any()


@pytest.mark.parametrize("setting", ["daylight_balance", "navy_detail", "plate_detail"])
def test_material_controls_are_bounded(setting):
    for bad in (-0.01, 1.01, float("nan")):
        with pytest.raises(ValueError, match="calibration"):
            Profile(0.85, 2, 7, **{setting: bad})


def test_london_treatments_respect_material_and_alpha():
    src = np.zeros((120, 200, 3), np.uint8)
    src[:, :75] = [202, 161, 130]
    src[:, 75:150] = [25, 31, 44]
    src[::2, 75:150] += 6
    src[:, 150:] = [110, 195, 210]
    mask = np.full((120, 200, 1), 255, np.uint8)
    mask[95:] = 0
    bg = np.full_like(src, 118)

    def render(**kwargs):
        f = Finish(Profile(1, 0, 0, **kwargs), src.shape[:2], "cpu")
        return f.frame(src, mask, bg, None, [], 8)

    base = render()
    light = render(daylight_balance=1)
    weave = render(navy_detail=1)
    plate = render(plate_detail=1)
    assert light[25, 25, 1] < base[25, 25, 1]
    assert np.array_equal(light[:, 120:], base[:, 120:])
    assert np.array_equal(weave[:, :65], base[:, :65])
    assert np.array_equal(weave[:, 160:], base[:, 160:])
    assert weave[:80, 100, 1].std() > base[:80, 100, 1].std()
    assert np.array_equal(plate[:95], base[:95])
    assert plate[110, 50, 0] > base[110, 50, 0]
    assert np.array_equal(weave[95:], base[95:])
    assert np.array_equal(light[95:], base[95:])


def test_london_knit_correction_excludes_hair():
    image = np.full((120, 160, 3), [25, 31, 44], np.uint8)
    image[::2] += 5
    mask = np.full((120, 160, 1), 255, np.uint8)

    def output(amount):
        finish = Finish(
            Profile(1, 0, 0, navy_detail=amount, fabric_top=0.385), image.shape[:2], "cpu"
        )
        return finish.frame(image, mask, image, None, [], 0)

    source = output(0)
    detailed = output(1)
    assert np.array_equal(source[:46], detailed[:46])
    assert not np.array_equal(source[55:], detailed[55:])


def test_native_detail_cache_and_integrity(scene, tmp_path):
    from scene_render.temporal import center_index, prepare_detail

    assert [center_index(i, 60) for i in range(5)] == [1, 3, 5, 8, 10]
    path = prepare_detail(tmp_path, scene, workers=1)
    # A flat signal can't contribute any recovered texture.
    assert not np.any(np.load(path / "delta.npy"))
    profile = tmp_path / "London" / "scene.json"
    profile.write_text(json.dumps(dict(json.loads(profile.read_text()), temporal_detail=1)))
    with Session(tmp_path, "London", scene, start=7) as session:
        session.render(tmp_path / "segment.mp4", 7, 10)
        assert session.audit["detail"]["frames"] == 25
    (path / "delta.npy").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Detail analysis"):
        Session(tmp_path, "London", scene)


def test_temporal_requires_both_sides():
    from scene_render.temporal import recover

    y = np.full((96, 160), 100, np.uint8)
    corner = y.copy()
    corner[30:60, 60:120] += 80
    assert not recover([corner, corner, corner, y, y]).any()
    detail = recover([corner] * 5)
    assert 0 < abs(detail).max() <= 80
    assert detail[30, 60] > 0 > detail[29, 60]


def test_combined_optics_preserve_coverage_and_determinism():
    profile = Profile(0.85, 12, 14, bicubic=1, temporal_detail=1, local_contrast=1,
                      material_light=1, camera_finish=1, grain=0.75)
    src = np.full((96, 160, 3), 170, np.uint8)
    mask = np.zeros((96, 160, 1), np.uint8)
    mask[:, 65:95] = 255
    normals = (32, np.zeros((24, 24, 3), np.float32))
    delta = np.ones((96, 160), np.int8)
    finish = Finish(profile, mask.shape[:2], "cpu")
    with pytest.raises(ValueError, match="native-grid"):
        finish.frame(src, mask, src, normals, [], 8)
    a = finish.frame(src, mask, src, normals, [], 8, delta)
    b = finish.frame(src, mask, src, normals, [], 8, delta)
    np.testing.assert_array_equal(a, b)
    empty = finish.frame(src, mask * 0, src, normals, [], 8, delta)
    np.testing.assert_array_equal(a[:, :60], empty[:, :60])
    assert not np.array_equal(a, empty)


def test_reconstruction_is_independent_and_verified(scene, tmp_path):
    from scene_render.temporal import prepare_detail

    detail = prepare_detail(tmp_path, scene, workers=1)
    cache = prepare_detail(tmp_path, scene, workers=1, reconstruction=True)
    assert cache != detail and (detail / "detail.json").exists()
    profile = tmp_path / "London" / "scene.json"
    profile.write_text(json.dumps({**json.loads(profile.read_text()), "reconstruction": 1}))
    with Session(tmp_path, "London", scene, start=4) as session:
        assert "detail" not in session.audit
        assert session.audit["reconstruction"]["method"] == "backprojection-v1"
        session.render(tmp_path / "check.mp4", 4, 7)
    (cache / "delta.npy").write_bytes(b"changed")
    with pytest.raises(ValueError, match="analysis mismatch"):
        Session(tmp_path, "London", scene)
