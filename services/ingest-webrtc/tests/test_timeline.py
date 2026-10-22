"""Timeline scheduling, idle loop, stall accounting and the head-start rule."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))
from app.timeline import Timeline, closest_anchor_end, head_start_required, idle_frame, idle_loop_frame, settle_frames, stable_idle_end  # noqa: E402


def frames(n, value):
    return np.full((n, 2, 2, 3), value, dtype=np.uint8)


def test_future_clips_play_in_order_and_idle_fills_gaps():
    tl = Timeline(fps=25, still=frames(1, 0)[0], idle_frames=frames(3, 9), transition_seconds=0, join_blend_frames=0)
    gen = tl.generation
    assert tl.schedule(1.0, np.ones(48000, np.int16), frames(25, 1), gen) == (1.0, 2.0)
    assert tl.schedule(5.0, np.ones(24000, np.int16), frames(25, 2), gen) == (5.0, 6.0)   # frames outlast audio
    assert tl.frame_at(0.5)[1] == "idle:front"
    assert tl.frame_at(1.5)[0][0, 0, 0] == 1 and tl.frame_at(1.5)[1] == "clip"
    assert tl.frame_at(3.0)[1] == "idle:front"
    assert tl.frame_at(5.9)[0][0, 0, 0] == 2
    # idle loop with a crossfaded wrap: 8 frames, 2 blended -> loop of 6; frame 0 leans on frame 6
    seq = np.arange(8, dtype=np.uint8) * 10
    tl2 = Timeline(fps=4, idle_frames=seq[:, None, None, None], transition_seconds=0, idle_crossfade_seconds=0.5)
    assert tl2.idle_crossfade == 2
    shown = [int(tl2.frame_at(t / 4)[0].reshape(-1)[0]) for t in range(8)]
    assert shown[2:6] == [20, 30, 40, 50] and shown[6] == shown[0] and 0 < shown[0] < 60 and shown[0] > shown[1]


def test_audio_packets_follow_clip_timing():
    tl = Timeline(fps=25)
    tl.schedule(1.0, np.full(48000, 7, np.int16), frames(25, 1), tl.generation)
    assert tl.audio_packet(0.5, 960).sum() == 0
    packet = tl.audio_packet(0.99, 960)            # straddles the clip start
    assert packet[:480].sum() == 0 and packet[-100:].tolist() == [7] * 100
    assert tl.audio_packet(1.5, 960).tolist() == [7] * 960


def test_stale_generation_is_dropped_and_interrupt_clears_everything():
    tl = Timeline(fps=25, still=frames(1, 0)[0])
    gen = tl.generation
    tl.schedule(0.0, np.ones(4800, np.int16), frames(3, 1), gen)
    tl.promise(0.0, 10.0, gen)
    tl.interrupt()
    assert tl.schedule(0.0, np.ones(4800, np.int16), frames(3, 1), gen) is None
    assert tl.clips == [] and tl.promises == []
    assert tl.frame_at(0.05)[1] == "still" and tl.stalls == 0


def test_stalls_count_only_inside_promised_windows_without_a_clip():
    tl = Timeline(fps=25, still=frames(1, 0)[0])
    gen = tl.generation
    tl.promise(2.0, 4.0, gen)
    tl.frame_at(1.0); tl.frame_at(2.5); tl.frame_at(3.0)
    assert tl.stalls == 2
    tl.schedule(2.0, np.ones(96000, np.int16), frames(50, 1), gen)   # the promise is fulfilled
    assert tl.promises == []
    tl.frame_at(2.5)
    assert tl.stalls == 2


def test_head_start_rule():
    assert head_start_required(14.0, 0.87, 1.3) == 1.3 + 14 * (1 / 0.87 - 1) + 1.0
    assert head_start_required(60.0, 1.2, 4.0) == 5.0                 # faster than real time: no deficit
    assert head_start_required(60.0, 0.87, 1.3) > head_start_required(14.0, 0.87, 1.3)


def test_idle_frame_wrap_is_a_dissolve_from_the_continuation():
    seq = np.array([0, 10, 20, 30, 40, 50, 60, 70, 80, 90], dtype=np.uint8)[:, None, None, None]
    k = 3                                   # loop plays 0..6, frames 7,8,9 fade into 0,1,2
    assert int(idle_frame(seq, 6, k)[0, 0, 0]) == 60
    first = int(idle_frame(seq, 7, k)[0, 0, 0])        # index 7 wraps to j=0
    assert 50 < first <= 70 and int(idle_frame(seq, 1, k)[0, 0, 0]) < first
    assert int(idle_frame(seq, 3, k)[0, 0, 0]) == 30
    assert int(idle_frame(seq, 0, 0)[0, 0, 0]) == 0 and int(idle_frame(seq[:1], 5, 3)[0, 0, 0]) == 0


def test_idle_loop_grows_without_moving_the_frame_on_screen():
    """Appending footage while the loop plays must not jump."""
    a = np.arange(10, dtype=np.uint8)[:, None, None, None] * 10               # one continuous recording
    tl = Timeline(fps=4, idle_frames=a, transition_seconds=0, idle_crossfade_seconds=0.5)
    shown = [int(tl.frame_at(t / 4)[0].reshape(-1)[0]) for t in range(5)]     # cursor at 4 (frame 40)
    tl.add_idle(np.arange(10, 15, dtype=np.uint8)[:, None, None, None] * 10)
    assert int(tl.frame_at(5 / 4)[0].reshape(-1)[0]) == 50                    # continues, no modulo jump
    assert shown[2:] == [20, 30, 40] and 0 < shown[1] < shown[0] < 90      # head frames dissolve from the tail (80, 90)


def test_idle_loop_dissolves_across_segments_and_the_wrap():
    a = np.arange(0, 100, 10, dtype=np.uint8)[:, None, None, None]            # 10 frames, 0..90
    b = np.full((8, 1, 1, 1), 200, np.uint8)
    k = 2
    # a plays 0..7 (8 frames), then b's head blended with a's continuation (80, 90)
    assert int(idle_loop_frame([a, b], 7, k)[0, 0, 0]) == 70
    first_of_b = int(idle_loop_frame([a, b], 8, k)[0, 0, 0])
    assert 80 < first_of_b < 200 and first_of_b < int(idle_loop_frame([a, b], 9, k)[0, 0, 0]) < 200
    assert int(idle_loop_frame([a, b], 10, k)[0, 0, 0]) == 200
    wrapped = int(idle_loop_frame([a, b], 14, k)[0, 0, 0])
    assert 0 < wrapped < 200 and int(idle_loop_frame([a, b], 16, k)[0, 0, 0]) == 20


def test_switching_between_idle_and_a_clip_is_a_dissolve():
    idle = np.zeros((4, 1, 1, 1), np.uint8)
    tl = Timeline(fps=4, idle_frames=idle, transition_seconds=0.5)            # 2-frame dissolve
    tl.schedule(1.0, np.ones(48000, np.int16), np.full((8, 1, 1, 1), 90, np.uint8), tl.generation)
    assert int(tl.frame_at(0.0)[0].reshape(-1)[0]) == 0
    assert int(tl.frame_at(0.25)[0].reshape(-1)[0]) == 0
    first, second = (int(tl.frame_at(t)[0].reshape(-1)[0]) for t in (1.0, 1.25))
    assert 0 < first < second < 90 and int(tl.frame_at(1.5)[0].reshape(-1)[0]) == 90
    back = int(tl.frame_at(3.0)[0].reshape(-1)[0])                            # clip over: back to idle, dissolving from 90
    assert tl.loop("front").cursor == 0                                        # the loop restarted at its anchor when the clip ended
    assert 0 < back < 90 and int(tl.frame_at(3.75)[0].reshape(-1)[0]) == 0


def test_idle_growth_waits_while_the_wrap_dissolve_is_on_screen():
    a = np.arange(0, 100, 10, dtype=np.uint8)[:, None, None, None]            # k = 2, play region 8 frames
    tl = Timeline(fps=4, idle_frames=a, transition_seconds=0, idle_crossfade_seconds=0.5)
    for t in range(8):
        tl.frame_at(t / 4)
    tl.frame_at(8 / 4)                                                         # cursor 8 -> wraps to j=0: in the dissolve
    tl.add_idle(np.full((6, 1, 1, 1), 200, np.uint8))
    assert len(tl.idle_segments[0]) == 10 and tl.idle_frame_count == 16       # staged, counted, not yet visible
    tl.frame_at(9 / 4)
    assert len(tl.idle_segments[0]) == 10
    tl.frame_at(10 / 4)                                                        # j=2: out of the dissolve, publish
    assert len(tl.idle_segments[0]) == 16 and not tl.loop("front").pending


def test_idle_loop_growth_after_a_wrap_does_not_jump():
    a = np.arange(0, 100, 10, dtype=np.uint8)[:, None, None, None]            # loop of 8 (k = 2)
    tl = Timeline(fps=4, idle_frames=a, transition_seconds=0, idle_crossfade_seconds=0.5)
    for t in range(13):
        tl.frame_at(t / 4)
    assert int(tl.frame_at(13 / 4)[0].reshape(-1)[0]) == 50
    tl.add_idle(np.full((20, 1, 1, 1), 200, np.uint8))                        # loop grows to 28
    assert int(tl.frame_at(14 / 4)[0].reshape(-1)[0]) == 60                    # still the next frame, not 14 % 28
    assert int(tl.frame_at(15 / 4)[0].reshape(-1)[0]) == 70


def test_idle_modes_switch_at_scheduled_times_and_fall_back_to_front():
    front = np.zeros((6, 1, 1, 1), np.uint8)
    tl = Timeline(fps=4, idle_frames=front, transition_seconds=0, join_blend_frames=0)
    tl.set_mode(1.0, "working", tl.generation)
    assert tl.frame_at(0.5)[1] == "idle:front"
    assert tl.frame_at(1.25)[1] == "idle:front"                                # no working footage yet: front
    tl.add_idle(np.full((6, 1, 1, 1), 200, np.uint8), name="working")
    image, source = tl.frame_at(1.5)
    assert source == "idle:working" and int(image.reshape(-1)[0]) == 200
    tl.set_mode(2.0, "front", tl.generation)
    assert tl.frame_at(2.25)[1] == "idle:front"
    tl.interrupt()
    assert tl.mode_switches == [] and tl.mode_at(5.0) == "front"


def test_truncate_cuts_tagged_clips_with_a_fade_and_keeps_the_reply():
    tl = Timeline(fps=25, transition_seconds=0)
    gen = tl.generation
    tl.schedule(1.0, np.full(96000, 1000, np.int16), frames(50, 100), gen, tag="filler")    # 1.0 - 3.0
    tl.schedule(3.5, np.full(48000, 1000, np.int16), frames(25, 1), gen, tag="filler")      # 3.5 - 4.5 dropped
    tl.schedule(2.5, np.full(48000, 7, np.int16), frames(25, 2), gen)                        # the reply, untouched
    assert tl.truncate(2.2, "filler") == (2, 2.2)
    fillers = tl.clips_tagged("filler")
    assert len(fillers) == 1 and fillers[0][1] == 2.2 and len(fillers[0][3]) == 30
    audio = fillers[0][2]
    assert len(audio) == 48000 * 12 // 10 and audio[-1] == 0 and audio[-3840] == 1000       # 80 ms fade to silence
    assert tl.clips_tagged("reply")[0][1] == 3.5 and tl.audio_packet(2.6, 960)[0] == 7
    affected, end = tl.truncate(2.0, "filler", settle_to=frames(1, 0)[0], settle_count=5)
    clip = tl.clips_tagged("filler")[0]
    assert (affected, end) == (1, 2.2) and len(clip[3]) == 30 and int(clip[3][-1][0, 0, 0]) == 0 and 0 < int(clip[3][26][0, 0, 0]) < 100
    assert settle_frames(frames(1, 10)[0], frames(1, 0)[0], 2)[0][0, 0, 0] == 5


def test_turn_clips_get_a_short_dissolve():
    idle = np.zeros((8, 1, 1, 1), np.uint8)
    tl = Timeline(fps=25, idle_frames=idle, transition_seconds=0.5)      # 12-frame dissolve for ordinary switches
    tl.schedule(1.0, np.zeros(48000, np.int16), np.full((25, 1, 1, 1), 200, np.uint8), tl.generation, tag="turn")
    tl.frame_at(0.9)
    values = [int(tl.frame_at(1.0 + i / 25)[0].reshape(-1)[0]) for i in range(6)]
    assert tl.frame_at(1.0)[1] == "clip:turn"
    assert values[0] < values[3] and values[4] == 200 and values[5] == 200                   # fully there after 4 frames


def test_finalized_loop_cuts_at_the_frame_closest_to_its_start():
    # a take that drifts away and comes back near its first frame at index 9, then drifts again
    values = [0, 10, 20, 30, 40, 30, 20, 10, 5, 1, 30, 50, 70]
    a = np.array(values, dtype=np.uint8)[:, None, None, None]
    tl = Timeline(fps=4, idle_frames=a, transition_seconds=0, idle_crossfade_seconds=0.5)
    loop = tl.loop("front")
    assert loop.effective_crossfade() == 2
    assert loop.finalize(min_seconds=1.5, fps=4)                              # candidates from index 6 on: index 9 (value 1) wins
    assert loop.finalized and len(loop.frames) == 9 and loop.effective_crossfade() == 0
    shown = [int(tl.frame_at(t / 4)[0].reshape(-1)[0]) for t in range(11)]
    assert shown[2:7] == [20, 30, 40, 30, 20] and shown[8:11] == [5, 0, 10]   # 5 -> 0 stands in for 5 -> 1: no held frame
    assert not Timeline(fps=4, idle_frames=a[:3]).loop("front").finalize(1.5, 4)      # too short to cut
    loop.restart()
    assert not loop.ready and loop.frame_count == 0


def test_legacy_opt_in_blends_remain_available_for_comparison():
    tl = Timeline(fps=25, idle_frames=frames(20, 0), join_blend_frames=3)
    assert tl.idle_crossfade == 0 and tl.transition_frames == 0
    tl.schedule(1.0, np.full(48000, 10, np.int16), frames(25, 2), tl.generation, tag="filler")     # nearly the same pose: cut
    tl.schedule(3.0, np.full(48000, 10, np.int16), frames(25, 90), tl.generation, tag="filler")    # far apart: 3-frame blend
    assert int(tl.frame_at(0.96)[0][0, 0, 0]) == 0
    assert int(tl.frame_at(1.0)[0][0, 0, 0]) == 2
    assert int(tl.frame_at(2.0)[0][0, 0, 0]) == 0                                                # back to idle: cut
    blended = [int(tl.frame_at(3.0 + i / 25)[0][0, 0, 0]) for i in range(4)]
    assert 0 < blended[0] < blended[1] < blended[2] < 90 and blended[3] == 90


def test_overlapping_reply_takes_video_priority_at_the_same_time_as_audio():
    tl = Timeline(fps=25)
    tl.schedule(1.0, np.full(48000, 10, np.int16), frames(25, 10), tl.generation, tag="filler")
    tl.schedule(1.5, np.full(48000, 90, np.int16), frames(25, 90), tl.generation, tag="reply")
    assert int(tl.frame_at(1.48)[0][0, 0, 0]) == 10
    assert int(tl.frame_at(1.5)[0][0, 0, 0]) == 90
    assert tl.audio_packet(1.5, 960)[0] == 90


def test_silent_tail_selects_an_actual_rest_like_frame():
    tail = np.array([50, 40, 10, 0, 5, 30], dtype=np.uint8)[:, None, None, None]
    end = closest_anchor_end(tail, np.zeros((1, 1, 1), np.uint8), first=2)
    assert end == 4 and int(tail[end - 1][0, 0, 0]) == 0


def test_neutral_idle_stops_before_a_large_pose_drift():
    values = np.array([0] * 4 + [1, 2, 3, 2, 3, 4, 7, 10, 12, 10, 2], np.uint8)[:, None, None, None]
    assert stable_idle_end(values, fps=4, max_delta=6, min_seconds=2) == 9
    assert stable_idle_end(values[:10], fps=4, max_delta=6, min_seconds=2) == 10


def test_finalizing_idle_does_not_move_the_current_playback_cursor():
    values = np.array([0, 10, 20, 10, 1, 30, 40, 50, 2, 60], dtype=np.uint8)[:, None, None, None]
    tl = Timeline(fps=4, idle_frames=values)
    for i in range(7):
        tl.frame_at(i / 4)
    loop = tl.loop("front")
    assert loop.cursor == 6
    assert loop.finalize(min_seconds=1, fps=4)
    assert loop.cursor == 6 and len(loop.frames) == 8                        # cut before index 8 (value 2), the frame most like 0
    assert int(tl.frame_at(7 / 4)[0][0, 0, 0]) == 50


def test_truncate_drops_a_clip_that_barely_started():
    tl = Timeline(fps=25, transition_seconds=0)
    tl.schedule(1.0, np.full(48000, 1000, np.int16), frames(25, 1), tl.generation, tag="filler")
    assert tl.truncate(1.3, "filler") == (1, 1.3) and tl.clips_tagged("filler") == []       # 0.3 s in: dropped, not cut
    tl.schedule(2.0, np.full(48000, 1000, np.int16), frames(25, 1), tl.generation, tag="filler")
    assert tl.truncate(2.7, "filler") == (1, 2.7) and tl.clips_tagged("filler")[0][1] == 2.7   # 0.7 s in: cut


def test_partial_chunk_keeps_unfulfilled_reply_promise():
    tl = Timeline(fps=25)
    tl.promise(1, 5, tl.generation)
    tl.schedule(1, np.zeros(48000, np.int16), frames(25, 10), tl.generation)
    assert tl.promises == [(2, 5)]
    tl.frame_at(3)
    assert tl.stalls == 1
    tl.schedule(3, np.zeros(48000, np.int16), frames(25, 10), tl.generation)
    assert tl.promises == [(2, 3), (4, 5)]


def test_reply_silent_tail_suppresses_overlapping_filler_audio():
    tl = Timeline(fps=25)
    tl.schedule(0, np.full(96000, 100, np.int16), frames(50, 1), tl.generation, tag="filler")
    tl.schedule(0.5, np.full(4800, 200, np.int16), frames(25, 2), tl.generation)
    assert tl.audio_packet(0.58, 1920).tolist() == [200] * 960 + [0] * 960
    assert not tl.audio_packet(0.8, 960).any()


def test_playback_wait_credits_buffer_and_models_slow_rendering():
    from app.timeline import playback_wait
    import pytest
    assert playback_wait(10, 10, 0.5, 1) == 0
    assert playback_wait(10, 2, 0.5, 1) == 9
    assert playback_wait(10, 2, 2, 1) == 1
    for ratio in (0, -1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            playback_wait(10, 2, ratio, 1)


def test_chunk_simulation_never_runs_out_at_constant_render_rate():
    from app.timeline import playback_wait
    for ratio in (0.3, 0.5, 0.84, 1, 1.5):
        for buffered in (1, 3, 10):
            wait = playback_wait(10, buffered, ratio, 1)
            for chunk in range(buffered, 10):
                ready = (chunk + 1 - buffered) / ratio
                assert ready <= wait + chunk


def test_idle_return_selects_matching_real_frame_without_dissolving():
    values = np.array([0, 20, 40, 60, 80, 81, 80, 40], np.uint8)[:, None, None, None]
    tl = Timeline(fps=25, idle_frames=values, join_blend_frames=0)
    tl.loop("front").finalized = True
    tl.loop("front").wrap_blend = 0
    tl.schedule(0, np.zeros(48000, np.int16), np.full((25, 1, 1, 1), 80, np.uint8), tl.generation)
    tl.frame_at(.96)
    image, source = tl.frame_at(1)
    assert source == "idle:front" and image.item() == 80
    assert tl.frame_at(1.04)[0].item() == 81
    assert tl.join_count == 1 and tl.join_delta_max == 0


def test_join_metrics_include_adjacent_speaking_clips():
    tl = Timeline(fps=25, join_blend_frames=0)
    tl.schedule(0, np.zeros(48000, np.int16), frames(25, 10), tl.generation)
    tl.schedule(1, np.zeros(48000, np.int16), frames(25, 50), tl.generation)
    tl.frame_at(.96)
    tl.frame_at(1)
    assert tl.join_count == 1 and tl.join_delta_max == 40


def test_clip_frames_advance_once_per_tick_despite_float_roundoff():
    tl = Timeline(fps=25, join_blend_frames=0)
    clip = np.arange(100, dtype=np.uint8)[:, None, None, None]
    tl.schedule(1.2, np.zeros(48000 * 4, np.int16), clip, tl.generation)
    assert [tl.frame_at(1.2 + i / 25)[0].item() for i in range(100)] == list(range(100))


def test_thinking_handoff_finishes_existing_glance_without_speeding_it_up():
    from app.timeline import thinking_handoff_delay
    assert thinking_handoff_delay(50, 100, 25, 0) == 44 / 25
    assert thinking_handoff_delay(95, 100, 25, 0) == 0
    assert thinking_handoff_delay(50, 100, 25, 1) == 19 / 25
    assert thinking_handoff_delay(95, 100, 25, 1) == 74 / 25


def test_playback_budget_accounts_for_batched_silent_tail():
    from app.timeline import playback_wait
    # Observed regression: 3.78 s reply, last .42 s of speech + .8 s tail
    # requires TWO 1.12 s renders before that final speech can be published.
    ratio = .905
    wait = playback_wait(3.78, 1.12, ratio, 1.12, tail_seconds=.8)
    final_speech_ready = 4 * 1.12 / ratio  # two ordinary pieces + two final calls
    final_speech_due = wait + 3 * 1.12
    assert final_speech_due >= final_speech_ready
    unsafe = playback_wait(3.78, 1.12, ratio, 1.12)
    assert unsafe + 3 * 1.12 < final_speech_ready
    # Tail fits within the existing last chunk: no extra GPU call.
    assert playback_wait(3.5, 1.12, ratio, 1.12, tail_seconds=.8) == playback_wait(3.5, 1.12, ratio, 1.12)
    # Fully rendered media needs no speculative delay regardless of tail.
    assert playback_wait(3.78, 5.0, ratio, 1.12, tail_seconds=.8) == 0


def test_tail_budget_covers_final_batch_across_speeds_and_lengths():
    import math
    from app.timeline import playback_wait
    chunk = 1.12
    for ratio in (.5, .8, 1.0, 1.5):
        for duration in (1.3, 2.0, 2.24, 3.5, 3.78, 8.7, 12.1):
            wait = playback_wait(duration, chunk, ratio, chunk, tail_seconds=.8)
            pieces = [min(chunk, duration - start) for start in np.arange(0, duration - 1e-6, chunk)]
            # First piece is already buffered. Each later speech piece becomes
            # available after its complete GPU batch; the last includes the tail.
            available = 0.0
            for index, length in enumerate(pieces[1:], 1):
                tail = .8 if index == len(pieces) - 1 else 0
                available += math.ceil((length + tail) / chunk - 1e-6) * chunk / ratio
                assert wait + index * chunk >= available - 1e-6


def test_default_join_has_no_double_image():
    tl = Timeline(fps=25, idle_frames=frames(10, 10))
    tl.frame_at(0)
    tl.schedule(.04, np.zeros(4800, np.int16), frames(3, 90), tl.generation)
    assert [tl.frame_at(i / 25)[0][0, 0, 0] for i in (1, 2, 3)] == [90, 90, 90]
    assert tl._blend is None


def test_pose_matching_preserves_motion_and_audio():
    values = np.array([0, 10, 20, 30, 40, 50, 60, 70], np.uint8)[:, None, None, None]
    tl = Timeline(fps=25, idle_frames=values)
    tl.loop("front").finalized, tl.loop("front").wrap_blend = True, 0
    tl.frame_at(0)
    start = tl.match_idle_start(.04, values[3], max_wait=.16)
    assert start == .16
    assert tl.loop("front").cursor == 0
    audio = np.arange(4800, dtype=np.int16)
    clip = np.full((3, 1, 1, 1), 30, np.uint8)
    tl.schedule(start, audio, clip, tl.generation)
    assert [tl.frame_at(i / 25)[0].item() for i in range(1, 5)] == [10, 20, 30, 30]
    assert np.array_equal(tl.audio_packet(start, len(audio)), audio)
    assert np.array_equal(tl.clips[0][3], clip)


def test_pose_planning_cannot_prune_clip_or_cross_mode_switch():
    tl = Timeline(fps=25, idle_frames=frames(30, 0))
    tl.loop("front").finalized, tl.loop("front").wrap_blend = True, 0
    tl.frame_at(0)
    tl.schedule(0, np.zeros(48000, np.int16), frames(25, 1), tl.generation)
    tl.match_idle_start(3, frames(1, 0)[0])
    assert len(tl.clips) == 1
    tl.set_mode(3.08, "thinking", tl.generation)
    assert tl.match_idle_start(3, frames(1, 0)[0]) == 3


def test_interruption_preserves_pose_for_idle_entry():
    values = np.array([0, 20, 40, 60, 80, 81, 80, 40], np.uint8)[:, None, None, None]
    tl = Timeline(fps=25, idle_frames=values)
    tl.loop("front").finalized, tl.loop("front").wrap_blend = True, 0
    tl.schedule(0, np.ones(48000, np.int16), np.full((25, 1, 1, 1), 80, np.uint8), tl.generation)
    tl.frame_at(.2)
    tl.interrupt()
    assert tl.frame_at(.24)[0].item() == 80
    assert not np.any(tl.audio_packet(.24, 960))
    assert tl.frame_at(.28)[0].item() == 81


def test_adjacent_chunks_cannot_expose_idle_at_a_float_boundary():
    tl = Timeline(fps=25, idle_frames=frames(10, 0))
    audio = np.ones(53760, np.int16)  # exactly 1.12 seconds
    tl.promise(32.28, 38, tl.generation)
    tl.schedule(32.28 + 3.36, audio, frames(28, 100), tl.generation)
    tl.schedule(32.28 + 4.48, audio, frames(28, 101), tl.generation)
    tl.frame_at(36.72)
    image, source = tl.frame_at(36.76)
    assert source == "clip" and image[0, 0, 0] == 101
    assert tl.stalls == 0
    assert np.all(tl.audio_packet(36.76, 960) == 1)


@pytest.mark.parametrize('origin',[0.1, 1.28, 32.28, 61.04, 123.12])
def test_sample_clock_keeps_long_chunk_sequences_contiguous(origin):
    tl = Timeline(fps=25, idle_frames=frames(10, 0))
    audio = np.ones(53760, np.int16)
    for i in range(30):
        tl.schedule(origin + i * 1.12, audio, frames(28, 10), tl.generation)
    assert all(a[1] == b[0] for a, b in zip(tl.clips, tl.clips[1:]))
    for i in range(30):
        assert tl.frame_at(origin + i * 1.12)[1] == 'clip'


def test_reply_endpoint_matches_listening_poses_without_changing_speech():
    from app.timeline import closest_loop_end
    frames=np.array([0,0,30,80,90],np.uint8)[:,None,None,None].repeat(3,axis=3)
    loop=np.array([0,80,80],np.uint8)[:,None,None,None].repeat(3,axis=3)
    end,delta=closest_loop_end(frames,loop,first=2)
    assert end == 4 and delta == 0
    idle=Timeline(idle_frames=loop).loop('front');idle.finalized=True;idle.wrap_blend=0
    idle.enter_from(frames[end-1]);assert np.array_equal(idle.frame(),frames[end-1])


def _glance(count=100):
    """Frames scripted like the thinking loop: out 0-10, away 10-60, back 60-70 (mirror of
    the way out), a nod 75-87, a blink 90-94, rest otherwise."""
    import numpy as np
    level = np.zeros(count)
    for i in range(count):
        if i <= 10:
            level[i] = i / 10
        elif i < 60:
            level[i] = 1 + 0.3 * np.sin(i)
        elif i <= 70:
            level[i] = (70 - i) / 10
        elif 75 < i < 87:
            level[i] = 0.4
        elif 90 <= i < 94:
            level[i] = 0.1
    frames = np.ones((count, 16, 16, 3)) * 100 + level[:, None, None, None] * 60
    frames[13:60, :, :8] += 40                                   # lingering: a pose the return never passes through
    return frames.astype(np.uint8)


def test_glance_profile_finds_rest_frames_and_exact_shortcuts():
    from app.timeline import glance_profile
    rest, shortcuts = glance_profile(_glance())
    assert rest[70] and rest[74] and rest[88] and rest[96] and not rest[80] and not rest[91]
    assert shortcuts[3] == 67 and shortcuts[9] == 61
    assert 30 not in shortcuts                                   # lingering away: no matching return frame


def test_glance_handoff_takes_the_earliest_seamless_start():
    from app.timeline import glance_handoff, glance_profile
    rest, shortcuts = glance_profile(_glance())
    delay, jump = glance_handoff(3, 0, 25, rest, shortcuts)       # on the way out: return along the same path
    assert jump == (0, 67) and delay == 3 / 25
    delay, jump = glance_handoff(30, 0, 25, rest, shortcuts)      # away: wait for the return, not the nod and blink
    assert jump is None and delay == 40 / 25
    delay, jump = glance_handoff(80, 0, 25, rest, shortcuts)      # nodding: right after the nod
    assert jump is None and delay == 7 / 25


def test_loop_jump_moves_the_cursor_on_its_frame():
    import numpy as np
    from app.timeline import Timeline
    tl = Timeline(25, still=np.zeros((4, 4, 3), np.uint8))
    loop = tl.loop("thinking")
    loop.frames, loop.finalized, loop.wrap_blend = np.arange(100, dtype=np.uint8)[:, None, None, None].repeat(4, 1).repeat(4, 2).repeat(3, 3), True, 0
    tl.frame_at(0.0)
    tl.jump_loop(0.2, "thinking", 67, tl.generation)               # frame index 5
    for i in range(1, 8):
        tl.frame_at(i / 25)
    assert loop.cursor == 67 + 2


def test_join_refinement_can_be_limited_to_allowed_loop_frames():
    import numpy as np
    from app.timeline import Timeline
    tl = Timeline(25, still=np.zeros((4, 4, 3), np.uint8))
    tl.add_idle(np.zeros((50, 4, 4, 3), np.uint8), True)
    loop = tl.loop("thinking")
    frames = np.zeros((100, 4, 4, 3), np.uint8)
    frames[76:88] = 200                                           # "the nod" looks most like the target
    loop.frames, loop.finalized, loop.wrap_blend = frames, True, 0
    tl.set_mode(0.0, "thinking", tl.generation)
    for i in range(0, 71):
        tl.frame_at(i / 25)
    target = np.full((4, 4, 3), 200, np.uint8)
    assert round(tl.match_idle_start(71 / 25, target, max_wait=0.4) * 25) >= 76
    allowed = np.ones(100, bool); allowed[76:88] = False
    assert round(tl.match_idle_start(71 / 25, target, max_wait=0.4, allowed=allowed) * 25) < 76


def test_clips_never_start_mid_blink():
    from app.timeline import blink_free
    values = np.arange(40, dtype=np.uint8)[:, None, None, None]
    tl = Timeline(fps=25, idle_frames=values)
    loop = tl.loop("front")
    loop.finalized, loop.wrap_blend = True, 0
    loop.joinable = blink_free(40, 25, [0.2])                   # blink: frames 3-13 are off limits
    assert not loop.joinable[3:14].any() and loop.joinable[14]
    tl.frame_at(0)
    def loop_frame(at):                                         # the loop frame the join is judged on
        return (loop.cursor + round(at * 25) - 1 - tl._last_index) % 40
    start = tl.match_idle_start(.16, values[5])                 # the closest look (frame 5) is mid-blink
    assert loop.joinable[loop_frame(start)] and start <= .16 + .5 + 1e-9
    loop.joinable = None
    assert loop_frame(tl.match_idle_start(.16, values[5])) == 5      # without a mask: the closest frame
