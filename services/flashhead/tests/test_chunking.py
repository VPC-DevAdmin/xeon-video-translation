"""Chunk arithmetic for the FlashHead render service. No torch."""

import base64
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))
from app.chunking import AudioContext, ChunkSpec, decode_pcm, fit_chunk  # noqa: E402

PRO = ChunkSpec(frame_num=33, motion_frames=5, fps=25, sample_rate=16000, cached_seconds=8)


def test_pro_chunk_is_28_frames_and_17920_samples():
    assert (PRO.frames, PRO.samples, round(PRO.seconds, 2)) == (28, 17920, 1.12)
    assert PRO.as_dict()["samples_per_chunk"] == 17920


def test_fit_chunk_pads_and_reports_covered_frames():
    audio, covered = fit_chunk(np.ones(8000, np.float32), PRO)
    assert len(audio) == 17920 and audio[8000:].sum() == 0
    assert covered == 13          # 0.5 s of audio -> ceil(12.5) frames
    audio, covered = fit_chunk(np.ones(17920, np.float32), PRO)
    assert covered == 28
    audio, covered = fit_chunk(np.ones(20000, np.float32), PRO)
    assert len(audio) == 17920 and covered == 28
    assert fit_chunk(np.zeros(0, np.float32), PRO)[1] == 0


def test_pcm_round_trip_and_odd_payload():
    pcm = (np.array([0, 16384, -32768], np.int16)).tobytes()
    out = decode_pcm(base64.b64encode(pcm).decode())
    assert np.allclose(out, [0, 0.5, -1.0])
    try:
        decode_pcm(base64.b64encode(b"\x00").decode())
    except ValueError:
        pass
    else:
        raise AssertionError("odd byte count should fail")


def test_audio_context_window_is_the_last_frame_num_frames():
    ctx = AudioContext(PRO)
    assert ctx.window == (200 - 33, 200)
    window = ctx.push(np.ones(PRO.samples, np.float32))
    assert len(window) == 8 * 16000 and window[-1] == 1.0 and window[0] == 0.0
    ctx.reset()
    assert np.asarray(ctx.cache).sum() == 0


def test_lookahead_window_ends_at_the_chunk_and_never_commits_future_audio():
    from app.chunking import fit_lookahead
    spec = ChunkSpec(frame_num=33, motion_frames=5, fps=25, sample_rate=16000, cached_seconds=8, lookahead_frames=8)
    assert spec.lookahead_samples == 5120 and spec.as_dict()["lookahead_samples"] == 5120
    context = AudioContext(spec)
    chunk = np.full(spec.samples, 0.5, np.float32)
    ahead = fit_lookahead(np.full(1000, 0.25, np.float32), spec)
    assert len(ahead) == 5120 and ahead[1000:].sum() == 0
    window = context.with_lookahead(context.push(chunk), ahead)
    start, end = context.window
    assert len(window) == spec.cached_samples and (start, end) == (200 - 8 - 33, 192)
    # The chunk's audio occupies exactly the frames [end - 28, end) of the window.
    first_frame_sample = (end - spec.frames) * 640
    assert np.all(window[first_frame_sample:end * 640] == 0.5) and np.all(window[end * 640:end * 640 + 1000] == 0.25)
    # Lookahead is not committed: the next push starts after the real chunk.
    committed = context.push(np.zeros(spec.samples, np.float32))
    assert np.all(committed[-2 * spec.samples:-spec.samples] == 0.5)


def test_no_lookahead_keeps_the_original_window():
    context = AudioContext(PRO)
    committed = context.push(np.ones(PRO.samples, np.float32))
    assert context.with_lookahead(committed, np.zeros(0, np.float32)) is committed
    assert context.window == (200 - 33, 200)
