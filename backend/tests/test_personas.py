"""Persona capture checks: script matching and voice level rules (no models)."""

import numpy as np

from app.api.personas import RULES, script_match, voice_level_checks


def test_script_match_counts_words_in_order():
    script = "The quick brown fox jumps over the lazy dog."
    assert script_match(script, "the quick brown fox jumps over the lazy dog") == 1.0
    assert 0.5 < script_match(script, "the quick fox jumps over a dog") < 1.0
    assert script_match(script, "completely different words here") < 0.2
    assert script_match("", "anything") == 0.0


def test_voice_level_checks_flag_short_quiet_and_clipped_recordings():
    rate = 24000
    good = (0.2 * np.sin(np.linspace(0, 2 * np.pi * 220 * 26, rate * 26))).astype(np.float32)
    result = voice_level_checks(good, rate)
    assert result["ok"] and result["duration_seconds"] == 26.0 and -25 < result["level_dbfs"] < -10
    short = voice_level_checks(good[: rate * 5], rate)
    assert not short["ok"] and any("at least" in p for p in short["problems"])
    quiet = voice_level_checks(good * 0.002, rate)
    assert any("too quiet" in p for p in quiet["problems"])
    clipped = voice_level_checks(np.clip(good * 20, -1, 1), rate)
    assert any("clips" in p for p in clipped["problems"])
    silence = voice_level_checks(np.zeros(rate * 20, np.float32), rate)
    assert not silence["ok"]
    assert RULES["voice_min_seconds"] == 15


def _speech_like(seconds=30, rate=24000, seed=0):
    """Broadband bursts (syllables) with short pauses, over a very quiet floor."""
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(seconds * rate).astype(np.float32)
    t = np.arange(seconds * rate) / rate
    envelope = (np.sin(2 * np.pi * 3 * t) > -0.2) * (np.sin(2 * np.pi * 0.25 * t) > -0.7)
    return (0.1 * noise * envelope + 0.0003 * rng.standard_normal(len(t))).astype(np.float32)


def _lowpass(samples, rate, cutoff):
    spectrum = np.fft.rfft(samples)
    spectrum[np.fft.rfftfreq(len(samples), 1 / rate) > cutoff] = 0
    return np.fft.irfft(spectrum, len(samples)).astype(np.float32)


def test_voice_grade_rewards_clean_full_band_speech_and_names_the_problem():
    from app.api.persona_grade import grade_voice, voice_measures
    rate = 24000
    clean = _speech_like()
    measures = voice_measures(clean, rate)
    assert measures["bandwidth_hz"] > 11000 and measures["snr_db"] > 35
    good = grade_voice(measures, 28, 70)
    assert good["label"] == "Excellent" and not good["tips"]

    phone = grade_voice(voice_measures(_lowpass(clean, rate, 3400), rate), 28, 70)
    assert phone["label"] == "Poor" and "phone calls" in phone["tips"][0]
    assert 2500 < voice_measures(_lowpass(clean, rate, 3400), rate)["bandwidth_hz"] < 4000

    noisy = clean + 0.02 * np.random.default_rng(1).standard_normal(len(clean)).astype(np.float32)
    graded = grade_voice(voice_measures(noisy, rate), 28, 70)
    assert graded["label"] in ("Poor", "Fair") and "quiet room" in graded["tips"][0]

    short = grade_voice(measures, 9, 22)
    assert short["label"] in ("Poor", "Fair") and any("25 seconds" in tip for tip in short["tips"])


def test_portrait_grade_tracks_face_detail_and_light():
    from app.api.persona_grade import grade_portrait
    good = {"face_box": [300, 200, 380, 400], "faces": 1, "sharpness": 220, "brightness": 140,
            "surround_brightness": 120, "light_balance": 0.05, "render_crop": {"face_height_ratio": 0.47}}
    assert grade_portrait(good)["label"] == "Excellent"
    webcam = {**good, "face_box": [300, 200, 120, 130], "sharpness": 45}
    graded = grade_portrait(webcam)
    assert graded["label"] == "Poor" and any("higher-resolution" in t for t in graded["tips"])
    backlit = {**good, "brightness": 80, "surround_brightness": 190}
    assert grade_portrait(backlit)["label"] in ("Poor", "Fair")
    assert grade_portrait({"faces": 0})["label"] == "Poor"


def test_engine_spans_keep_sentence_pauses_and_bound_the_length():
    from app.api.personas import engine_spans
    words, t = [], 0.0
    for sentence in range(6):                       # 6 sentences of 8 words, 0.6 s between sentences
        for _ in range(8):
            words.append({"start": t, "end": t + 0.3}); t += 0.35
        t += 0.6
    words[24]["start"] += 2.0; words[24]["end"] += 2.0          # one long pause splits the reading
    spans = engine_spans(words, lo=4.0, hi=8.0, gap=0.8)
    assert spans
    for i, j in spans:
        assert 4.0 <= words[j]["end"] - words[i]["start"] <= 8.0
        assert not (i < 24 <= j)                    # never across the 2 s pause
    assert any(words[j]["end"] - words[i]["start"] > 5 for i, j in spans)   # sentence pauses kept inside
