"""Lines spoken by maya2 (no pace control) are budgeted, shortened and, failing that, kept."""
import json

import pytest

from app.config import settings
from app.pipeline import quality, speech_candidates, translate, tts


def test_maya_languages_have_a_character_budget():
    for language in ("ta", "te", "mr", "gu", "bn", "kn"):
        assert translate.char_budget(language, 8.4)
    assert translate.char_budget("ta", 8.4) == 96


def test_draft_returned_nearly_unchanged_gets_one_firmer_request(monkeypatch):
    draft = "x" * 160
    replies = iter([draft[:-4], "y" * 110, json.dumps({"equivalent": True, "issues": []})])
    asked = []

    def chat(messages, **_):
        asked.append(messages[0]["content"])
        return next(replies)

    monkeypatch.setattr(quality.llm, "configured", lambda: True)
    monkeypatch.setattr(quality.llm, "chat", chat)
    monkeypatch.setattr(quality, "issues", lambda *_: [])
    assert quality.rewrite_for_duration(draft, "source", "ta", 7.6, 11.0) == "y" * 110
    assert "must become shorter" in asked[1]


def test_unchanged_draft_says_why(monkeypatch):
    monkeypatch.setattr(quality.llm, "configured", lambda: True)
    monkeypatch.setattr(quality.llm, "chat", lambda *_, **__: "draft")
    monkeypatch.setattr(quality, "issues", lambda *_: [])
    with pytest.raises(ValueError, match="unchanged"):
        quality.rewrite_for_duration("draft", "source", "ta", 7.6, 7.8)


def _fitted(tmp_path, monkeypatch, readable_up_to):
    path = tmp_path / "segment-1.kept.wav"
    path.write_bytes(b"fitted")
    (tmp_path / "segment-1.kept.natural.wav").write_bytes(b"natural")
    speeds = []
    monkeypatch.setattr(tts, "_maybe_time_stretch", lambda p, target_duration, max_speed: speeds.append(max_speed - .01))
    monkeypatch.setattr(tts, "_probe_duration", lambda p: 11.5 / (speeds[-1] if p.read_bytes() == b"natural" and speeds else 1))
    monkeypatch.setattr(speech_candidates, "verify",
                        lambda *_: {"passed": (speeds[-1] if speeds else 1.0) <= readable_up_to})
    monkeypatch.setattr(speech_candidates, "accept_near", lambda v, *_: v)
    return path


def test_unreadable_fit_falls_back_to_gentler_speed(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "delivery_gate_strict", False)
    path = _fitted(tmp_path, monkeypatch, readable_up_to=1.2)
    t = {"segment": 1, "natural_seconds": 11.5, "spoken_text": "x"}
    verification, speed = tts._ease_fit(t, path, "ta", 1.3, {"passed": False, "reason": "content_mismatch"})
    assert verification["passed"] and speed == pytest.approx(1.15)
    assert t["timing_review_required"] and t["fit_fallback"]["planned_speed"] == 1.3


def test_strict_delivery_still_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "delivery_gate_strict", True)
    path = _fitted(tmp_path, monkeypatch, readable_up_to=1.2)
    with pytest.raises(tts.TTSError):
        tts._ease_fit({"segment": 1, "natural_seconds": 11.5, "spoken_text": "x"}, path, "ta", 1.3, {"passed": False})


def test_reply_in_the_source_language_is_noticed():
    english = "I want to buy a Dell XE7740 with 8 RTX Pro 6000 Blackwell Server Edition GPUs."
    tamil = "நான் Dell இலிருந்து XE7740 செர்வரையும், 8 RTX Pro 6000 Blackwell Server Edition GPUகளையும் வாங்க விரும்புகிறேன்."
    assert translate._left_untranslated(english, "en", "ta")
    assert not translate._left_untranslated(tamil, "en", "ta")
    assert not translate._left_untranslated(english, "en", "es")


def _meaning(monkeypatch, verdicts, rewrite="rewritten", fresh="from plain words"):
    """`verdicts` maps a line to the faults the judge finds in it."""
    from app.pipeline import quality
    monkeypatch.setattr(quality, "meaning_issues", lambda source, value, *_: verdicts.get(value, []))
    monkeypatch.setattr(quality, "issues", lambda *_: [])
    monkeypatch.setattr(translate.llm, "chat", lambda *_, **__: rewrite)
    monkeypatch.setattr(translate, "_spelled_out", lambda source, src: "plain source")
    monkeypatch.setattr(translate, "_translate_segment_llm", lambda text, *_: fresh)
    monkeypatch.setattr(translate, "_left_untranslated", lambda *_: False)


def test_faithful_budgeted_line_is_left_alone(monkeypatch):
    _meaning(monkeypatch, {})
    assert translate._keep_meaning("draft", "source", "en", "bn", 80) == "draft"


def test_changed_meaning_is_rewritten_with_the_faults_named(monkeypatch):
    _meaning(monkeypatch, {"draft": ["power efficient became powerful"]})
    assert translate._keep_meaning("draft", "source", "en", "bn", 80) == "rewritten"


def test_stubborn_mistranslation_is_redone_from_plain_words(monkeypatch):
    _meaning(monkeypatch, {"draft": ["wrong"], "rewritten": ["still wrong"]})
    assert translate._keep_meaning("draft", "source", "en", "bn", 80, seconds=8.4) == "from plain words"


def test_unrepairable_line_is_kept_rather_than_lost(monkeypatch):
    _meaning(monkeypatch, {"draft": ["wrong"], "rewritten": ["wrong"], "from plain words": ["wrong"]})
    assert translate._keep_meaning("draft", "source", "en", "bn", 80, seconds=8.4) in {"draft", "rewritten", "from plain words"}


def test_other_languages_are_not_checked():
    assert "es" not in translate._CHECKED_ADAPTATIONS and "bn" in translate._CHECKED_ADAPTATIONS
