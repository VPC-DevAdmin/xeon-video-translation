"""Pace condensing keeps a shorter line only when every difference is in an allowed category."""
import json

from app.pipeline import quality

SOURCE = "We're really excited to partner with a number of customers at a much cheaper price."
DRAFT = "Estamos realmente muy emocionados de asociarnos con un buen número de clientes a un precio mucho más barato."
SHORT = "Estamos emocionados de asociarnos con clientes a un precio mucho más barato."


def fake(monkeypatch, replies):
    queue = list(replies)
    monkeypatch.setattr(quality.llm, "configured", lambda: True)
    monkeypatch.setattr(quality.llm, "chat", lambda *a, **k: queue.pop(0))
    return queue


KEPT = json.dumps(dict(negations=True, numbers=True, names=True, list_items=True, comparison_degrees=True, claims=True, stance=True, lost=[]))


def differences(*rows):
    return json.dumps({"differences": [{"text": t, "category": c} for t, c in rows]})


def test_allowed_drops_are_accepted_and_reported(monkeypatch):
    fake(monkeypatch, [SHORT, differences(("really", "intensifier"), ("a number of", "vague_quantifier")), KEPT])
    text, dropped = quality.condense_for_pace(DRAFT, SOURCE, "es", 80)
    assert text == SHORT and [row["category"] for row in dropped] == ["intensifier", "vague_quantifier"]


def test_content_drop_is_refused_after_one_correction(monkeypatch):
    bad = SHORT.replace("mucho más barato", "barato")
    left = fake(monkeypatch, [bad, differences(("much cheaper", "content")), bad, differences(("much cheaper", "content"))])
    try:
        quality.condense_for_pace(DRAFT, SOURCE, "es", 80)
        raise AssertionError("accepted a content change")
    except ValueError as exc:
        assert "much cheaper (content)" in str(exc) and not left


def test_correction_can_recover(monkeypatch):
    bad = SHORT.replace("mucho más barato", "barato")
    fake(monkeypatch, [bad, differences(("much cheaper", "content")), SHORT, differences(("really", "intensifier")), KEPT])
    assert quality.condense_for_pace(DRAFT, SOURCE, "es", 80)[0] == SHORT


def test_light_level_keeps_vague_amounts(monkeypatch):
    fake(monkeypatch, [SHORT, differences(("a number of", "vague_quantifier"))] * 2)
    try:
        quality.condense_for_pace(DRAFT, SOURCE, "es", 80, level="light")
        raise AssertionError("light level dropped a vague amount")
    except ValueError as exc:
        assert "vague_quantifier" in str(exc)


def test_changed_number_never_reaches_the_review(monkeypatch):
    left = fake(monkeypatch, ["Gaudi 2 está listo.", "Gaudi 2 está listo."])
    try:
        quality.condense_for_pace("Gaudi 3 está realmente listo.", "Gaudi 3 is really ready.", "es", 18)
        raise AssertionError("accepted a changed number")
    except ValueError as exc:
        assert "numbers differ" in str(exc) and not left


def test_unreadable_or_unknown_review_counts_as_content(monkeypatch):
    fake(monkeypatch, ["not json"])
    assert quality.condensation_differences(SOURCE, DRAFT, SHORT, "es")[0]["category"] == "content"
    fake(monkeypatch, [differences(("x", "stylistic"))])
    assert quality.condensation_differences(SOURCE, DRAFT, SHORT, "es")[0]["category"] == "content"


def test_nothing_shorter_is_refused(monkeypatch):
    fake(monkeypatch, [DRAFT, DRAFT])
    try:
        quality.condense_for_pace(DRAFT, SOURCE, "es", 80)
        raise AssertionError("accepted an unchanged line")
    except ValueError as exc:
        assert "no shorter wording" in str(exc)


def test_second_check_refuses_what_the_first_let_through(monkeypatch):
    bad = SHORT.replace("mucho más barato", "barato")
    lost = json.dumps(dict(negations=True, numbers=True, names=True, list_items=True, comparison_degrees=False,
                           claims=True, stance=True, lost=["much cheaper became cheaper"]))
    fake(monkeypatch, [bad, differences(("much", "intensifier")), lost] * 2)
    try:
        quality.condense_for_pace(DRAFT, SOURCE, "es", 80)
        raise AssertionError("accepted a weakened comparison")
    except ValueError as exc:
        assert "comparison_degrees" in str(exc)
    fake(monkeypatch, ["unreadable"])
    assert quality.protected_lost(DRAFT, SHORT, "es")
