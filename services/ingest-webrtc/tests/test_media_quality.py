"""Continuous reply resampling, renderer lookahead, A/V offset, sync probe, loop lag, encoder."""
import asyncio
import fractions
from types import SimpleNamespace

import numpy as np
import pytest

from app import assistant as module
from app import gpu_media
from app.timeline import IdleLoop, Timeline


def tone(seconds, rate=24000, hz=220):
    t = np.arange(int(seconds * rate)) / rate
    return (8000 * np.sin(2 * np.pi * hz * t)).astype(np.int16)


def test_stream_resampler_has_no_dips_at_piece_edges():
    source = tone(4.48)                                   # four renderer pieces at 24 kHz
    piece = 26880
    whole = module.resample(source, 24000, 48000)
    stream = module.StreamResampler(24000, 48000)
    joined = np.concatenate([stream.push(source[i:i + piece]) for i in range(0, len(source), piece)] + [stream.flush()])
    separate = np.concatenate([module.resample(source[i:i + piece], 24000, 48000) for i in range(0, len(source), piece)])
    assert abs(len(joined) - len(whole)) <= 2
    inner = slice(4800, len(whole) - 4800)
    assert np.max(np.abs(joined[inner].astype(int) - whole[inner].astype(int))) <= 2
    # The old per-piece path diverged from the continuous signal around each edge.
    edge = 2 * piece
    assert np.max(np.abs(separate[edge - 32:edge + 32].astype(int) - whole[edge - 32:edge + 32].astype(int))) > 50


def test_pcm_queue_peek_does_not_consume():
    queue = module.PcmQueue()
    queue.push(np.arange(5, dtype=np.int16)); queue.push(np.arange(5, 10, dtype=np.int16))
    assert queue.peek(7).tolist() == list(range(7)) and len(queue) == 10
    assert queue.pop(3).tolist() == [0, 1, 2] and queue.peek(100).tolist() == list(range(3, 10))


@pytest.mark.asyncio
async def test_reply_piece_sends_following_audio_as_lookahead(tmp_path):
    calls = []

    class Renderer:
        samples, lookahead_samples = 1600, 400

        async def render(self, pcm, reset, generation, motion, lookahead=None):
            calls.append((len(pcm), None if lookahead is None else lookahead.copy()))
            return np.zeros((int(np.ceil(len(pcm) / 640)), 1, 1, 3), np.uint8), 0.0

    session = module.Assistant("a", tmp_path, np.zeros((1, 1, 3), np.uint8), "en", "test")
    session.renderer = Renderer()
    try:
        speech = np.arange(3200, dtype=np.int16)
        following = np.full(1000, 7, np.int16)
        await session.render_reply_piece(speech, np.zeros(9600, np.int16), False, 0, True, lookahead16=following)
        assert [n for n, _ in calls] == [1600, 1600]
        assert calls[0][1].tolist() == list(range(1600, 2000))      # inside the piece
        assert np.all(calls[1][1] == 7) and len(calls[1][1]) == 400  # from the next piece
    finally:
        await session.client.aclose()


def test_renderer_fingerprint_changes_only_when_lookahead_is_on():
    renderer = module.Renderer(None)
    renderer.spec = {"frames_per_chunk": 28, "samples_per_chunk": 17920, "seconds_per_chunk": 1.12}
    plain = renderer.fingerprint()
    assert "lookahead" not in plain and renderer.lookahead_samples == 0
    renderer.spec["world_size"] = 2
    assert renderer.fingerprint() == plain                 # more GPUs: same footage, same caches
    renderer.spec["lookahead_samples"] = 5120
    assert renderer.fingerprint()["lookahead"] == 5120


def test_audio_offset_delays_audio_against_video():
    timeline = Timeline(25, still=np.zeros((2, 2, 3), np.uint8), audio_offset_seconds=0.04)
    audio = np.ones(48000, np.int16)
    timeline.schedule(1.0, audio, np.zeros((25, 2, 2, 3), np.uint8), 0)
    assert not timeline.audio_packet(1.0, 960).any()                # 40 ms later than the first frame
    assert timeline.audio_packet(1.04, 960).all()
    assert timeline.frame_at(1.0)[1] == "clip"


def test_vectorized_idle_entry_matches_the_frame_by_frame_search():
    rng = np.random.default_rng(3)
    frames = rng.integers(0, 255, (60, 32, 32, 3), dtype=np.uint8)
    loop = IdleLoop(0, frames); loop.finalized = True
    previous = frames[37].copy(); previous[:4] = 0
    loop.enter_from(previous)
    target = previous[::8, ::8].astype(np.int16)
    scores = [np.abs(frames[i, ::8, ::8].astype(np.int16) - target).mean()
              + 0.2 * np.abs(frames[(i + 1) % 60, ::8, ::8].astype(np.int16) - frames[i, ::8, ::8].astype(np.int16)).mean()
              for i in range(60)]
    assert loop.cursor == int(np.argmin(scores)) == 37


def test_sync_probe_puts_tone_onset_on_the_first_white_frame(tmp_path):
    session = module.Assistant("a", tmp_path, np.full((64, 64, 3), 128, np.uint8), "en", "test")
    try:
        asyncio.run(session.client.aclose())
        result = session.sync_probe(2, 1.0)
        assert len(result["markers"]) == 2
        start, end, audio, frames, tag = session.timeline.clips[0]
        assert tag == "probe" and frames[2, 0, 0, 0] == 0 and frames[3, 0, 0, 0] == 255
        onset = int(np.flatnonzero(audio)[0])
        assert abs(onset - 3 * 48000 // 25) <= 1 and result["markers"][0] == pytest.approx(start + 0.12, abs=1e-3)
    finally:
        pass


def test_sync_probe_endpoint_is_off_by_default(monkeypatch):
    from fastapi import HTTPException
    monkeypatch.setattr(module, "SYNC_PROBE", False)
    with pytest.raises(HTTPException) as error:
        asyncio.run(module.sync_probe("x", module.SyncProbe()))
    assert error.value.status_code == 404


@pytest.mark.asyncio
async def test_loop_lag_records_a_blocked_loop():
    lag = module.LoopLag(period=0.005)
    task = asyncio.create_task(lag.run())
    await asyncio.sleep(0.02)
    import time
    time.sleep(0.06)                                       # block the loop like a large synchronous copy would
    await asyncio.sleep(0.02)
    task.cancel()
    status = lag.status()
    assert status["max_ms"] >= 40 and status["over_40ms"] >= 1


def test_encoder_uses_source_rate_long_gop_and_bounded_vbv(monkeypatch):
    created = []

    class Codec(SimpleNamespace):
        pass

    monkeypatch.setattr(gpu_media, "av", SimpleNamespace(CodecContext=SimpleNamespace(create=lambda *a: created.append(Codec()) or created[-1])))
    codec = gpu_media.encoder(512, 512, 2000000)
    assert codec.framerate == fractions.Fraction(25) and codec.time_base == fractions.Fraction(1, 25)
    assert codec.gop_size == 250 and codec.options["preset"] == "p4" and codec.options["forced-idr"] == "1"
    assert codec.options["bufsize"] == str(800000)


def test_bitrate_range_is_configurable_and_validated(monkeypatch):
    import aiortc.codecs.h264 as h264
    saved = (h264.DEFAULT_BITRATE, h264.MIN_BITRATE, h264.MAX_BITRATE)
    try:
        assert gpu_media.configure_bitrate() == (2200000, 1200000, 4000000)
        encoder = h264.H264Encoder()
        assert encoder.target_bitrate == 2200000
        encoder.target_bitrate = 10_000_000
        assert encoder.target_bitrate == 4000000
        monkeypatch.setenv("WEBRTC_H264_MIN_BITRATE", "5000000")
        with pytest.raises(ValueError):
            gpu_media.configure_bitrate()
    finally:
        h264.DEFAULT_BITRATE, h264.MIN_BITRATE, h264.MAX_BITRATE = saved


@pytest.mark.asyncio
async def test_fast_renderer_schedules_the_reply_before_tts_finishes(tmp_path, monkeypatch):
    import base64, json
    monkeypatch.setattr(module, "PROGRESS_FILLERS", False)
    session = module.Assistant("a", tmp_path, np.zeros((1, 1, 3), np.uint8), "en", "test")
    await session.client.aclose()
    release, scheduled, rendered = asyncio.Event(), [], []
    pcm = base64.b64encode(np.ones(26880 + 96, np.int16).tobytes()).decode()

    class Response:
        async def __aenter__(self): return self
        async def __aexit__(self, *args): pass
        def raise_for_status(self): pass
        async def aiter_lines(self):
            yield json.dumps({"type": "reply", "text": "One two three four five six seven eight nine ten."})
            for _ in range(3):
                yield json.dumps({"type": "audio", "pcm_b64": pcm})
            await release.wait()                       # the last sentence is still being synthesized
            yield json.dumps({"type": "audio", "pcm_b64": pcm})

    session.client = SimpleNamespace(stream=lambda *a, **k: Response())
    session.renderer = SimpleNamespace(samples=17920, seconds=1.12, ratio=1.4, first_chunk_seconds=0.8,
                                       lookahead_samples=0, chunk_seconds=[0.8, 0.8, 0.8])

    async def render(piece, audio48, last, generation, reset, lookahead16=None, publish=None):
        rendered.append(len(piece))
        if len(rendered) == 3:
            await asyncio.sleep(0.01)
            release.set()
        return np.zeros((28, 1, 1, 3), np.uint8), audio48, 1

    session.render_reply_piece = render
    session.timeline.last_end = lambda: 0
    session.notify = lambda kind, **values: scheduled.append((len(rendered), values)) if kind == "reply_scheduled" else None
    await session.reply(np.zeros(16000, np.int16), 0)
    assert scheduled and scheduled[0][0] < 4               # decided before the final TTS audio arrived
    assert session.metrics["turn_stages"][-1]["early_start"] is True
    # Below the threshold the same reply waits for TTS completion.
    monkeypatch.setattr(module, "EARLY_START_RATIO", 2.0)
    release.clear(); rendered.clear(); scheduled.clear()
    await session.reply(np.zeros(16000, np.int16), 0)
    assert session.metrics["turn_stages"][-1]["early_start"] is False


def test_nvenc_bitrate_reconfiguration_is_rate_limited(monkeypatch):
    encoder = gpu_media.NvencEncoder()
    encoder.codec = SimpleNamespace(bit_rate=1_000_000)
    monkeypatch.setenv("WEBRTC_BITRATE_HOLD_SECONDS", "15")
    monkeypatch.setenv("WEBRTC_BITRATE_CUT_HOLD_SECONDS", "2")
    encoder.target_bitrate = 1_300_000
    assert encoder._bitrate_change_due(100.0)                       # first raise applies
    encoder.codec.bit_rate = 1_300_000
    encoder.target_bitrate = 1_700_000
    assert not encoder._bitrate_change_due(110.0)                   # second raise waits out the hold
    assert encoder._bitrate_change_due(115.5)
    encoder.codec.bit_rate = 1_700_000
    encoder.target_bitrate = 1_100_000
    assert not encoder._bitrate_change_due(116.0)                   # moderate cut right after a change waits
    assert encoder._bitrate_change_due(117.6)
    encoder.codec.bit_rate = 1_100_000
    encoder.target_bitrate = 500_000
    assert encoder._bitrate_change_due(117.7)                       # severe congestion cut is immediate
    encoder.codec.bit_rate = 500_000
    encoder.target_bitrate = 420_000
    assert not encoder._bitrate_change_due(200.0)                   # -16%: not worth an IDR


def test_motion_spikes_counts_lurch_frames():
    from app.timeline import motion_spikes
    calm = np.zeros((10, 16, 16, 3), np.uint8)
    for i in range(10):
        calm[i] = i                                        # steady 1-level change per frame
    assert motion_spikes(calm)[0] == 0
    lurch = calm.copy(); lurch[5] = 40
    count, peak = motion_spikes(lurch)
    assert count == 2 and peak > 30                       # into and out of the jerked frame


@pytest.mark.asyncio
async def test_make_clip_keeps_the_calmest_take(tmp_path, monkeypatch):
    monkeypatch.setattr(module, "CLIP_TAKES", 3)  # opt-in (ASSISTANT_CLIP_TAKES)
    session = module.Assistant("a", tmp_path, np.zeros((1, 1, 3), np.uint8), "en", "test")
    await session.client.aclose()
    session.renderer = SimpleNamespace(samples=16000, has_pose=lambda pose: False, lookahead_samples=0)
    takes = iter([40, 0, 90])

    async def speak(text, pause=None):
        return np.ones(24000, np.int16)

    async def render_all(pcm, motion, pose="front"):
        frames = np.zeros((40, 4, 4, 3), np.uint8)
        jump = next(takes)
        frames[20:] = jump                                 # one hard cut of size `jump`
        return frames

    session.speak, session.render_all = speak, render_all
    session.timeline.add_idle(np.zeros((25, 4, 4, 3), np.uint8))
    await session.make_clip("opener_think", "Let me think.")
    clip = session.clips["opener_think"][0]
    assert not clip.frames.any()                           # the take without a cut was kept
    assert session.metrics["clip_takes"][-1] == {"kind": "opener_think", "text": "Let me think.", "lurch_frames": 0, "max_change": 0.0, "takes": 2}


@pytest.mark.asyncio
async def test_reviewed_listening_loop_survives_the_session_that_plays_it(tmp_path, monkeypatch):
    import hashlib
    import json
    monkeypatch.setattr(module, "CACHE_DIR", tmp_path / "personas")
    session = module.Assistant("a", tmp_path, np.full((16, 16, 3), 128, np.uint8), "en", "test", persona_id="p")
    session.renderer.spec = {"frames_per_chunk": 28, "samples_per_chunk": 17920, "seconds_per_chunk": 1.12}
    session.renderer.model = {"model": "pro"}
    try:
        source = session._idle_file("front")
        source.parent.mkdir(parents=True)
        np.savez(source, idle=np.zeros((306, 16, 16, 3), np.uint8), finalized=np.array(True), wrap_blend=np.array(2))
        root = source.parent / "listening"
        root.mkdir()
        np.savez_compressed(root / "listening.npz", idle=np.ones((300, 16, 16, 3), np.uint8))
        digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()  # noqa: E731
        before = digest(source)
        (root / "manifest.json").write_text(json.dumps({
            "policy": "bounded-listening-v1", "reviewed": True, "fps": 25, "frames": 300,
            "source_sha256": before, "candidate_sha256": digest(root / "listening.npz")}))
        assert await session._load_idle("front")
        await session.grow_idle("front", 12)          # already finalized: only the save/trim tail runs
        assert len(session.timeline.loop("front").frames) == 300   # not trimmed
        assert digest(source) == before               # the render it is bound to is not replaced
    finally:
        await session.client.aclose()


def test_teeth_are_toned_but_skin_highlights_and_closed_mouths_are_not():
    from app.teeth import tone
    frame = np.zeros((512, 512, 3), np.uint8)
    frame[:] = (217, 166, 140)                     # skin
    frame[250:256, 230:290] = (240, 245, 245)      # a nose-like highlight on skin
    frame[300:330, 220:300] = (211, 123, 132)      # lips
    frame[308:320, 235:285] = (245, 248, 250)      # teeth between them
    out = tone(frame, gain=0.88)
    assert out[314, 260].mean() < 0.92 * frame[314, 260].mean()
    assert np.array_equal(out[250:256, 230:290], frame[250:256, 230:290])
    closed = frame.copy()
    closed[308:320, 235:285] = (211, 123, 132)
    assert tone(closed, gain=0.88) is closed and tone(frame, gain=1.0) is frame


@pytest.mark.asyncio
async def test_greeting_plays_once_after_connecting_and_joins_the_history(tmp_path):
    session = module.Assistant("a", tmp_path, np.full((16, 16, 3), 128, np.uint8), "en", "test")
    try:
        session.timeline.add_idle(np.full((50, 16, 16, 3), 128, np.uint8), True)
        session.greeting = "Hi, I'm Jeff. How can I help?"
        frames = np.full((25, 16, 16, 3), 128, np.uint8)
        session.clips["greeting"].append(module.Clip("greeting", session.greeting, np.zeros(48000, np.int16), frames, "front"))
        assert not await session.greet()                 # not connected yet
        session.connected = True
        assert await session.greet()
        assert session.timeline.clips[-1][4] == "filler"
        assert session.history == [{"role": "assistant", "content": "Hi, I'm Jeff. How can I help?"}]
        assert not await session.greet()                 # once per session
    finally:
        await session.client.aclose()


@pytest.mark.asyncio
async def test_no_greeting_once_the_user_has_spoken(tmp_path):
    session = module.Assistant("a", tmp_path, np.full((16, 16, 3), 128, np.uint8), "en", "test")
    try:
        session.timeline.add_idle(np.full((50, 16, 16, 3), 128, np.uint8), True)
        session.greeting, session.connected = "Hello there, how can I help?", True
        session.clips["greeting"].append(module.Clip("greeting", session.greeting, np.zeros(48000, np.int16),
                                                     np.full((25, 16, 16, 3), 128, np.uint8), "front"))
        session.turn = asyncio.get_running_loop().create_future()
        assert not await session.greet() and not session.history
        session.turn.cancel()
    finally:
        await session.client.aclose()


def test_persona_greeting_wins_and_can_be_disabled(monkeypatch):
    assert module.greeting_text("en", "Hi, I'm Jeff.") == "Hi, I'm Jeff."
    assert module.greeting_text("en", None) == module.FILLERS["en"]["greeting"][0]
    monkeypatch.setattr(module, "GREETING_ENABLED", False)
    assert module.greeting_text("en", "Hi, I'm Jeff.") is None


def test_first_frame_uses_the_encoder_opened_during_negotiation(monkeypatch):
    opened = []

    class Codec:
        def __init__(self, width, height, bitrate):
            self.width, self.height, self.bit_rate = width, height, bitrate
        def open(self):
            opened.append(self)
        def encode(self, frame):
            return []

    monkeypatch.setattr(gpu_media, "encoder", lambda w, h, b=0: Codec(w, h, b))
    gpu_media.prewarm(512, 512)
    enc = gpu_media.NvencEncoder()
    enc.target_bitrate = 1234567
    frame = SimpleNamespace(width=512, height=512, pict_type=None)
    list(enc._encode_frame(frame, False))
    assert enc.codec is opened[0] and enc.codec.bit_rate == 1234567
    assert gpu_media.take_prewarmed(512, 512) is None          # used once


@pytest.mark.asyncio
async def test_switching_engine_uses_its_own_clip_cache_and_payload(tmp_path, monkeypatch):
    monkeypatch.setattr(module, "CACHE_DIR", tmp_path / "personas")
    monkeypatch.setattr(module, "VOICE_ENGINES", ["xtts", "moss"])
    session = module.Assistant("a", tmp_path, np.full((16, 16, 3), 128, np.uint8), "en", "test", persona_id="p")
    session.renderer.spec = {"frames_per_chunk": 28, "samples_per_chunk": 17920, "seconds_per_chunk": 1.12}
    try:
        xtts_file = session._clip_file("opener_think", "Hi.")
        prefix = session._clip_prefix()
        made = []

        async def make_clip(kind, text):
            made.append((session.engine, kind, text))
        monkeypatch.setattr(session, "make_clip", make_clip)
        await session.set_engine("moss")
        await session.voice_task
        assert session.engine == "moss" and made and all(e == "moss" for e, _, _ in made)
        moss_file = session._clip_file("opener_think", "Hi.")
        assert moss_file.parent.name == "clips-moss" and xtts_file.parent.name == "clips"
        assert session._clip_prefix() != prefix
        await session.set_engine("nonsense")
        assert session.engine == "moss"
    finally:
        await session.client.aclose()


def test_a_reply_shorter_than_promised_does_not_count_stalls():
    tl = Timeline(25, still=np.zeros((4, 4, 3), np.uint8))
    tl.add_idle(np.zeros((50, 4, 4, 3), np.uint8), True)
    tl.promise(1.0, 5.0, tl.generation)
    tl.schedule(1.0, np.zeros(48000, np.int16), np.zeros((25, 4, 4, 3), np.uint8), tl.generation)
    tl.release_promises(tl.last_end(), tl.generation)
    for i in range(25, 125):
        tl.frame_at(i / 25)
    assert tl.stalls == 0


@pytest.mark.asyncio
async def test_speech_resuming_before_the_answer_is_answered_together(tmp_path, monkeypatch):
    import av
    monkeypatch.setenv("AVATAR_VAD_BACKEND", "energy")
    monkeypatch.setenv("AVATAR_ENDPOINT_SECONDS", "0.6")
    session = module.Assistant("a", tmp_path, np.full((16, 16, 3), 128, np.uint8), "en", "test")
    replies = []

    async def reply(samples, generation):
        replies.append(len(samples) / 16000)
        await asyncio.sleep(3600)                      # never answers: no reply becomes audible
    monkeypatch.setattr(session, "reply", reply)
    monkeypatch.setattr(session, "interrupt", lambda: None)

    def frames(pattern):
        t = 0
        for seconds, loud in pattern:
            for _ in range(int(seconds * 50)):
                n = np.arange(960) + t
                pcm = (6000 * np.sin(2 * np.pi * 220 * n / 48000)).astype(np.int16) if loud else np.zeros(960, np.int16)
                frame = av.AudioFrame.from_ndarray(pcm[None, :], format="s16", layout="mono")
                frame.sample_rate, frame.pts = 48000, t
                t += 960
                yield frame

    class Track:
        def __init__(self):
            self.it = frames([(1.0, False), (1.0, True), (0.8, False), (1.2, True), (1.0, False)])

        async def recv(self):
            await asyncio.sleep(0)
            try:
                return next(self.it)
            except StopIteration:
                raise module.MediaStreamError if hasattr(module, "MediaStreamError") else RuntimeError("ended")

    try:
        await session.consume(Track())
        await asyncio.sleep(0)
        assert len(replies) == 2
        assert replies[1] > replies[0] + 1.0           # the second turn carries the first phrase too
        assert session.metrics["merged_utterances"] == 1
    finally:
        for task in (session.turn,):
            if task:
                task.cancel()
        await session.client.aclose()


def test_acknowledgement_is_sized_to_the_predicted_wait(tmp_path):
    session = module.Assistant("a", tmp_path, np.full((16, 16, 3), 128, np.uint8), "en", "test")
    try:
        frames = np.zeros((10, 16, 16, 3), np.uint8)
        for kind, seconds in (("ack_quick", 1.2), ("opener_think", 2.4), ("ack_long", 3.5)):
            for i in range(2):
                session.clips[kind].append(module.Clip(kind, f"{kind} {i}", np.zeros(int(seconds * 48000), np.int16), frames, "front"))
        assert session.pick_ack(1.0)[1] == "ack_quick"             # nothing fits: the shortest
        assert session.pick_ack(2.0)[1] == "ack_quick"
        assert session.pick_ack(3.2)[1] == "opener_think"
        assert session.pick_ack(9.0)[1] == "ack_long"
        assert session.pick_ack(None)[1] == "opener_think"         # no prediction, no history
        picks = {session.pick_ack(9.0)[0].text for _ in range(6)}
        assert len(picks) == 2                                     # varied between turns
        session.metrics["turn_stages"] = [{"engine": session.engine, "ack_at": 1.0, "scheduled_playback": 9.0}]
        assert session.pick_ack(None)[1] == "ack_long"             # late text: this session's waits decide
        session.clips["ack_quick"].clear()
        assert session.pick_ack(2.0)[0].kind in ("opener_think", "ack_long")
    finally:
        asyncio.run(session.client.aclose())


def test_predicted_wait_grows_with_the_answer_and_the_engine(tmp_path):
    session = module.Assistant("a", tmp_path, np.full((16, 16, 3), 128, np.uint8), "en", "test")
    try:
        session.renderer.spec = {"frames_per_chunk": 28, "samples_per_chunk": 17920, "seconds_per_chunk": 1.12}
        session.renderer.chunk_seconds.extend([0.9] * 4)       # ~1.24x real time
        session.engine = "moss"
        short = session.predict_wait("Morning, what can I help you with?", 1.0, {"reply_text": 0.6}, 0.0)
        long = session.predict_wait(" ".join(["word"] * 70), 1.0, {"reply_text": 0.6}, 0.0)
        assert 2.0 < short < 5.0 and long > short
        session.engine = "xtts"
        assert session.predict_wait("Morning, what can I help you with?", 1.0, {"reply_text": 0.6}, 0.0) < short
        assert session.predict_wait("", 1.0, {}, 0.0) is None
    finally:
        asyncio.run(session.client.aclose())


def test_wait_prediction_corrects_itself_from_this_sessions_errors(tmp_path):
    session = module.Assistant("a", tmp_path, np.full((16, 16, 3), 128, np.uint8), "en", "test")
    try:
        session.renderer.spec = {"frames_per_chunk": 28, "samples_per_chunk": 17920, "seconds_per_chunk": 1.12}
        session.renderer.chunk_seconds.extend([0.9] * 4)
        before = session.predict_wait("Morning, what can I help you with?", 1.0, {"reply_text": 0.6}, 0.0)
        session.record_wait_error(10.0, 12.0)                     # answers have been starting 2 s later
        after = session.predict_wait("Morning, what can I help you with?", 1.0, {"reply_text": 0.6}, 0.0)
        assert abs(after - before - 2.0) < 1e-6
    finally:
        asyncio.run(session.client.aclose())


def test_questions_and_remarks_guess_the_wait_before_the_answer_text():
    assert module.looks_like_question("How do I fix a hole in my drywall")
    assert module.looks_like_question("Where are the extension cords?")
    assert module.looks_like_question("I need something for ants")
    assert not module.looks_like_question("Good morning everyone and thank you for joining today.")
