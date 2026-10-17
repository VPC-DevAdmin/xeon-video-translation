import sys
import pytest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[1]))
from app.noise_gate import NoiseGate


def feed(gate, level, seconds, vad=False, **kw):
    return [gate.speech(level, .02, vad, **kw) for _ in range(round(seconds / .02))]


def test_window_calibration_rejects_steady_noise_even_if_vad_false_positive():
    gate = NoiseGate()
    assert not any(feed(gate, 500, .8, True))
    assert not any(feed(gate, 500, 3, True))
    assert 499 < gate.floor < 501
    assert not any(feed(gate, 2000, .1, True))  # short loud event
    feed(gate, 500, .1)
    assert feed(gate, 2000, .3, True)[-1]


def test_noise_floor_adapts_and_does_not_learn_user_or_playback():
    gate = NoiseGate(window=1)
    feed(gate, 50, 1)
    feed(gate, 400, 2)
    assert gate.floor == pytest.approx(400)
    feed(gate, 4000, 2, True, active=True)
    assert gate.floor == pytest.approx(400)
    feed(gate, 5000, 2, False, playback=True)
    assert gate.floor == pytest.approx(400)
    feed(gate, 50, 2)
    assert gate.floor == pytest.approx(50)


def test_vad_and_sustained_onset_required_and_quieter_syllables_continue():
    gate = NoiseGate()
    feed(gate, 100, 1)
    assert not any(feed(gate, 2000, 1, False))
    feed(gate, 100, 6)
    assert not any(feed(gate, 400, .16, True))
    assert gate.speech(400, .02, True)
    assert gate.speech(160, .02, True, active=True)
    assert not gate.speech(100, .02, False, active=True)
