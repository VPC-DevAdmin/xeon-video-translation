import threading
import time

from app.config import settings
from app.pipeline import voice_swap


def _setup(monkeypatch, idle=0.05):
    calls = []
    monkeypatch.setattr(settings, "tts_voice_swap_url", "http://voice-swap:8000")
    monkeypatch.setattr(settings, "tts_maya_languages", "bn,ta")
    monkeypatch.setattr(settings, "tts_voice_swap_idle_seconds", idle)
    monkeypatch.setattr(voice_swap, "_post", lambda want: calls.append(want) or {"loaded": want, "changed": True, "seconds": 0.0})
    return calls


def test_off_by_default_does_nothing(monkeypatch):
    monkeypatch.setattr(settings, "tts_voice_swap_url", "")
    monkeypatch.setattr(voice_swap, "_post", lambda want: (_ for _ in ()).throw(AssertionError("called")))
    with voice_swap.voice_for("bn") as report:
        assert report is None


def test_indic_job_brings_maya_in_and_moss_back_when_idle(monkeypatch):
    calls = _setup(monkeypatch)
    with voice_swap.voice_for("bn"):
        assert calls == ["maya"]
    time.sleep(0.3)
    assert calls == ["maya", "moss"]


def test_other_languages_ask_for_moss_and_schedule_nothing(monkeypatch):
    calls = _setup(monkeypatch)
    with voice_swap.voice_for("es"):
        pass
    time.sleep(0.2)
    assert calls == ["moss"]


def test_a_following_indic_job_keeps_maya(monkeypatch):
    calls = _setup(monkeypatch, idle=0.15)
    with voice_swap.voice_for("bn"):
        pass
    with voice_swap.voice_for("ta"):
        time.sleep(0.4)          # the first job's timer fires during this job
        assert calls == ["maya", "maya"]
    time.sleep(0.4)
    assert calls == ["maya", "maya", "moss"]
