"""A line that ends early is slowed evenly within a bound, then may take one opener."""
import math
import struct
import subprocess
import wave

from app.pipeline import duration_gate


def tone(path, seconds, rate=16000):
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1); out.setsampwidth(2); out.setframerate(rate)
        out.writeframes(b"".join(struct.pack("<h", int(8000 * math.sin(i * 0.05))) for i in range(int(seconds * rate))))


def seconds(path):
    with wave.open(str(path), "rb") as f:
        return f.getnframes() / f.getframerate()


def whole(path):
    return {"intervals": [{"start": 0.0, "end": round(seconds(path), 3)}]}


SOURCE = {"intervals": [{"start": 0.0, "end": 11.7}]}


def test_take_that_ends_early_is_slowed_to_the_source_end(monkeypatch, tmp_path=None):
    import tempfile, pathlib
    folder = pathlib.Path(tempfile.mkdtemp()); take = folder / "take.wav"; tone(take, 11.1)
    report = duration_gate.assess(SOURCE, whole(take))
    assert not report["passed"]
    result, factor = duration_gate.slow_to_fill(take, SOURCE, whole, report, 0.07)
    assert result["passed"] and 1.04 < factor <= 1.07
    assert abs(seconds(take) - 11.66) < 0.05 and not list(folder.glob("*.slow-fill.wav"))


def test_slow_down_never_exceeds_its_bound(monkeypatch):
    import tempfile, pathlib
    take = pathlib.Path(tempfile.mkdtemp()) / "take.wav"; tone(take, 9.0)
    report = duration_gate.assess(SOURCE, whole(take))
    result, factor = duration_gate.slow_to_fill(take, SOURCE, whole, report, 0.07)
    assert factor == 1.07 and abs(seconds(take) - 9.63) < 0.05 and not result["passed"]


def test_take_inside_the_tolerance_or_late_is_untouched(monkeypatch):
    import tempfile, pathlib
    for length in (11.55, 12.4):
        take = pathlib.Path(tempfile.mkdtemp()) / "take.wav"; tone(take, length)
        report = duration_gate.assess(SOURCE, whole(take))
        result, factor = duration_gate.slow_to_fill(take, SOURCE, whole, report, 0.07)
        assert factor == 1.0 and result is report and abs(seconds(take) - length) < 0.001


def test_connective_leads_the_line_once(monkeypatch):
    assert duration_gate.with_connective("A Gaudi 3 készen áll.", "hu") == "Nos, a Gaudi 3 készen áll."
    assert duration_gate.with_connective("IBM Cloud is ready.", "en", 1) == "Well, IBM Cloud is ready."
    assert duration_gate.with_connective("Nos, a Gaudi 3 készen áll.", "hu") is None
    assert duration_gate.with_connective("Tehát kész.", "hu") is None
    assert duration_gate.with_connective("Text", "hu", 2) is None
    assert duration_gate.with_connective("કેમ છો", "gu") is None


def test_unreadable_take_is_left_alone(monkeypatch):
    import tempfile, pathlib
    take = pathlib.Path(tempfile.mkdtemp()) / "take.wav"; take.write_text("not audio")
    report = duration_gate.assess(SOURCE, {"intervals": [{"start": 0.0, "end": 11.1}]})
    result, factor = duration_gate.slow_to_fill(take, SOURCE, whole, report, 0.07)
    assert factor == 1.0 and result is report and take.read_text() == "not audio"
