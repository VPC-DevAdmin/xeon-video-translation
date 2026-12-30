"""A line's end moves to the measured end of its speech, and only then."""
from app.pipeline import duration_gate


def run(monkeypatch, segments, intervals, **kwargs):
    calls = []

    def activity(root, path, start=0.0, end=None):
        calls.append((start, end))
        return {"intervals": intervals[len(calls) - 1]}

    monkeypatch.setattr(duration_gate, "activity", activity)
    return duration_gate.extend_ends("cache", "audio.wav", segments, **kwargs), calls


def test_clipped_tail_is_extended_to_the_end_of_the_run(monkeypatch):
    segments = [{"start": 13.46, "end": 24.6}, {"start": 25.28, "end": 35.06}]
    moved, calls = run(monkeypatch, segments, [[{"start": 0.16, "end": 11.59}], [{"start": 0.1, "end": 10.1}]], total=36.0)
    assert moved == 2
    assert segments[0] == {"start": 13.46, "end": 25.05, "asr_end": 24.6}
    assert segments[1]["end"] == 35.38
    assert calls[0] == (13.46, 25.28)


def test_speech_that_runs_into_the_next_line_is_left_alone(monkeypatch):
    segments = [{"start": 0.0, "end": 5.0}, {"start": 5.6, "end": 9.0}]
    moved, _ = run(monkeypatch, segments, [[{"start": 0.1, "end": 5.6}], []], total=9.0)
    assert moved == 0 and segments[0]["end"] == 5.0 and "asr_end" not in segments[0]


def test_speech_that_stopped_before_the_recorded_end_is_left_alone(monkeypatch):
    segments = [{"start": 0.0, "end": 5.0}, {"start": 6.0, "end": 9.0}]
    moved, _ = run(monkeypatch, segments, [[{"start": 0.1, "end": 4.7}], []], total=9.0)
    assert moved == 0


def test_extension_is_bounded_and_not_repeated(monkeypatch):
    segments = [{"start": 0.0, "end": 5.0}, {"start": 8.0, "end": 9.0}]
    moved, _ = run(monkeypatch, segments, [[{"start": 0.1, "end": 7.0}], []], total=9.0)
    assert moved == 1 and segments[0]["end"] == 5.8
    again, calls = run(monkeypatch, segments, [[{"start": 0.1, "end": 7.0}], []], total=9.0)
    assert again == 0 and len(calls) == 0


def test_offset_places_the_measurement_on_the_full_recording(monkeypatch):
    segments = [{"start": 1.0, "end": 3.0}]
    moved, calls = run(monkeypatch, segments, [[{"start": 0.0, "end": 2.3}]], offset=20.0, total=4.0)
    assert moved == 1 and segments[0]["end"] == 3.3 and calls == [(21.0, 24.0)]
