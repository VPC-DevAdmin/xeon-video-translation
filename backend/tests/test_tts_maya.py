"""The maya2 voice path: which languages go to it, and the reference clip it clones from."""
import pytest

from app.config import settings
from app.pipeline import speech_candidates, tts_maya


def test_only_listed_model_languages_go_to_maya(monkeypatch):
    monkeypatch.setattr(settings, "tts_maya_languages", "ta, bn, xx, ES")
    assert tts_maya.languages() == {"ta", "bn"}
    monkeypatch.setattr(settings, "tts_maya_languages", "")
    assert tts_maya.languages() == set()


def test_reference_clip_ends_at_a_sentence_inside_the_allowed_length():
    words = [(0.5, 1.0, " I"), (1.0, 2.0, " would"), (2.0, 4.2, " like."), (4.4, 6.0, " Then"), (6.0, 8.8, " more."),
             (9.0, 11.0, " And"), (11.0, 12.0, " on.")]
    start, end, text = tts_maya.clip_span(words, 20.0)
    assert abs(start - 0.4) < 1e-6 and abs(end - 8.95) < 1e-6
    assert text == "I would like. Then more."


def test_reference_clip_without_a_sentence_end_keeps_the_words_that_fit():
    words = [(0.0, 3.0, " one"), (3.0, 6.0, " two"), (6.0, 9.0, " three"), (9.0, 12.0, " four")]
    start, end, text = tts_maya.clip_span(words, 12.0)
    assert (start, text) == (0.0, "one two three") and abs(end - 9.15) < 1e-6


def test_reference_without_speech_is_refused():
    with pytest.raises(RuntimeError):
        tts_maya.clip_span([], 5.0)


def test_a_loanword_in_either_script_compares_close():
    script = "நான் கிராபிக்ஸ் கார்டு வாங்க விரும்புகிறேன்"
    heard = "நான் Graphics Card வாங்க விரும்புகிறேன்"
    plain = speech_candidates.closeness(script, heard, "hi")   # a language compared as written
    assert speech_candidates.closeness(script, heard, "ta") > plain


def test_a_take_is_paced_to_its_target_within_bounds():
    assert tts_maya.tempo_for(6.0, None) is None
    assert tts_maya.tempo_for(6.0, 5.9) is None                 # within 3%: left alone
    assert abs(tts_maya.tempo_for(6.0, 5.0) - 1.2) < 1e-9       # spoken faster to fit
    assert tts_maya.tempo_for(9.0, 5.0) == tts_maya.TEMPO[1]    # no faster than the bound
    assert tts_maya.tempo_for(3.0, 5.0) == tts_maya.TEMPO[0]    # no slower than the bound
