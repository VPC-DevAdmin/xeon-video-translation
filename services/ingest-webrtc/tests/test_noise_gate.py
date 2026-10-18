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


def test_onset_speech_cannot_poison_echo_floor():
    from app.noise_gate import update_echo_floor
    gate = NoiseGate()
    feed(gate, 50, 1)
    echo = 50.0
    for _ in range(8):
        assert not gate.speech(2000, .02, True, playback=True)
        echo = update_echo_floor(echo, 2000, raw_voiced=True)
    assert echo == 50
    assert gate.speech(2000, .02, True, playback=True)
    assert 2000 > 2 * echo
    assert update_echo_floor(echo, 100, raw_voiced=False) == pytest.approx(55)


def test_barge_in_counts_speech_not_word_gaps():
    from app.noise_gate import BargeInGate
    gate = BargeInGate()
    for _ in range(18):assert not gate.speech(True, .02)
    for _ in range(20):assert not gate.speech(False, .02)
    assert gate.pending
    for _ in range(11):assert not gate.speech(True, .02)
    assert gate.speech(True, .02)


def test_barge_in_rejects_sparse_bursts_and_long_pauses():
    from app.noise_gate import BargeInGate
    gate = BargeInGate()
    for _ in range(12):
        for _ in range(4):assert not gate.speech(True, .02)
        for _ in range(20):assert not gate.speech(False, .02)
    gate.reset()
    for _ in range(20):assert not gate.speech(True, .02)
    for _ in range(26):assert not gate.speech(False, .02)
    assert not gate.pending
    for _ in range(20):assert not gate.speech(True, .02)


def test_barge_admission_uses_one_timer_without_weaker_noise_threshold():
    from app.noise_gate import BargeInGate
    noise, barge = NoiseGate(), BargeInGate()
    feed(noise,100,1)
    assert not noise.speech(160,.02,True,playback=True,pending=True,onset_required=False)
    decisions=[]
    for _ in range(30):
        qualified=noise.speech(1000,.02,True,playback=True,pending=barge.pending,onset_required=False)
        decisions.append(barge.speech(qualified,.02))
    assert not any(decisions[:-1]) and decisions[-1]
    assert noise.floor == pytest.approx(100)


def test_single_timer_still_rejects_noise():
    from app.noise_gate import BargeInGate
    noise,barge=NoiseGate(),BargeInGate()
    feed(noise,500,1)
    for _ in range(200):
        assert not barge.speech(noise.speech(600,.02,True,playback=True,pending=barge.pending,onset_required=False),.02)
