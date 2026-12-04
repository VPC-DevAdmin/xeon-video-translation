"""Sentence splitting and PCM events for the plan-then-speak assistant endpoint."""

import base64

import numpy as np

import app.api.assistant as assistant
from app.api.assistant import pcm_event, split_sentences


def test_split_sentences_keeps_units_and_cuts_run_ons_at_clauses():
    text = "Sure thing. Here is what I found! Does that help?"
    assert split_sentences(text) == ["Sure thing. Here is what I found! Does that help?"]   # short units merge
    assert split_sentences("Good morning! It's great to see you all here today, really.") == ["Good morning! It's great to see you all here today, really."]
    long = ", ".join(["clause number %d is here" % i for i in range(12)]) + "."
    parts = split_sentences(long, max_len=80)
    assert len(parts) > 1 and all(len(p) <= 81 for p in parts)
    assert " ".join(parts).replace(" ,", ",") .startswith("clause number 0")


def test_pcm_event_is_int16_base64_with_clipping():
    event = pcm_event(np.array([0.0, 0.5, 2.0, -3.0], dtype=np.float32), 3, True, "hi")
    pcm = np.frombuffer(base64.b64decode(event["pcm_b64"]), dtype=np.int16)
    assert pcm.tolist() == [0, 16383, 32767, -32767]
    assert (event["samples"], event["sentence_id"], event["final"], event["sample_rate"]) == (4, 3, True, 24000)


class _Word:
    def __init__(self, text, start, end):
        self.text, self.start, self.end = text, start, end


class _Transcript:
    def __init__(self, words):
        self.segments = [type("Seg", (), {"words": words})()]
        self.text = " ".join(w.text for w in words)


def test_verified_sentence_keeps_the_word_span_and_falls_back_to_the_stock_voice(monkeypatch):
    """Three cloned takes that do not carry the words: the stock voice says the sentence
    once when explicitly allowed; otherwise reject without changing the voice.
    The model and torch context are mocked: this test exercises verification policy."""
    import sys
    from contextlib import nullcontext
    from types import SimpleNamespace
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(inference_mode=nullcontext))
    sentence = "The meeting is at three tomorrow."
    used = []

    class Model:
        def inference(self, text, lang, latent, embedding, **kw):
            used.append(latent)
            return {"wav": np.ones(24000 * 6, dtype=np.float32) * 0.1}      # a 6 s take

    def fake_transcribe(wav, json_path, language, **kwargs):
        if used[-1] == "clone":
            return _Transcript([_Word("blah", 0.5, 0.9), _Word("blah", 1.0, 1.4)])
        return _Transcript([_Word(w, 1.0 + 0.3 * i, 1.2 + 0.3 * i) for i, w in enumerate(sentence.rstrip(".").split())])

    monkeypatch.setattr(assistant.transcribe, "transcribe", fake_transcribe)
    monkeypatch.setattr(assistant.tts, "XTTS_LANG_CODES", {"en": "en"}, raising=False)
    clone = {"gpt_cond_latent": "clone", "speaker_embedding": None}
    stock = {"gpt_cond_latent": "stock", "speaker_embedding": None}

    audio, match, heard, takes, fallback, style = assistant._verified_sentence(Model(), clone, sentence, "en", fallback_conditioning=stock)
    assert style is None                                # the mock model has no style encoder
    assert fallback is True and takes == 4 and match == 1.0 and heard.startswith("The meeting")
    # cut to the recognized span: first word start 1.0 - 0.3 pad .. last word end (1.2 + 0.3*5) + 0.35 pad
    assert abs(len(audio) / 24000 - ((2.7 + 0.35) - 0.7)) < 0.02

    used.clear()
    import pytest
    with pytest.raises(RuntimeError, match="selected voice was preserved"):
        assistant._verified_sentence(Model(), clone, sentence, "en")
    assert used == ["clone"] * 3


def test_alignment_accepts_contractions_and_interjection_spellings():
    words = [_Word("I'm", 0.2, 0.4), _Word("going", 0.4, 0.6), _Word("to", 0.6, 0.7), _Word("look", 0.7, 0.9), _Word("that", 0.9, 1.0), _Word("up.", 1.0, 1.3)]
    matched, first, last = assistant._aligned_span("I am going to look that up.", words)
    assert matched == 1.0 and (first, last) == (0.2, 1.3)
    matched, _, _ = assistant._aligned_span("Mm-hmm, getting closer.", [_Word("Mmm,", 0.1, 0.5), _Word("getting", 0.5, 0.8), _Word("closer.", 0.8, 1.2)])
    assert matched == 1.0
    matched, _, _ = assistant._aligned_span("Alright, here we go.", [_Word("All", 0.1, 0.2), _Word("right,", 0.2, 0.4), _Word("here", 0.4, 0.5), _Word("we", 0.5, 0.6), _Word("go.", 0.6, 0.8)])
    assert matched == 1.0


def test_sentences_get_a_pause_and_a_fade():
    audio = assistant.with_pause(np.ones(2400, np.float32), "Is that right?")
    assert len(audio) == 2400 + int((assistant.SENTENCE_PAUSE + 0.2) * 24000)
    assert audio[-1] == 0 and audio[2399] == 0 and 0 < audio[2200] < 1 and audio[0] == 1
    assert len(assistant.with_pause(np.ones(2400, np.float32), "Fine.")) == 2400 + int(assistant.SENTENCE_PAUSE * 24000)


def test_pause_can_be_overridden_per_call():
    assert len(assistant.with_pause(np.ones(2400, np.float32), "Fine.", pause=0.0)) == 2400


def test_alignment_rejects_internal_repetition_and_missing_edge_words():
    sentence = "We can explain how agents use these tools today"
    heard = "We can explain explain explain how agents use these tools today".split()
    words = [_Word(w, i * .2, (i + 1) * .2) for i, w in enumerate(heard)]
    assert assistant._aligned_span(sentence, words)[0] < assistant.MATCH_THRESHOLD
    words = [_Word(w, i * .2, (i + 1) * .2) for i, w in enumerate(sentence.split()[:-1])]
    assert assistant._aligned_span(sentence, words)[0] == 0


def test_speak_preserves_identity_by_default(monkeypatch):
    monkeypatch.delenv("ASSISTANT_ALLOW_STOCK_FALLBACK", raising=False)
    monkeypatch.setattr(assistant, "_speaker", lambda *a: (object(), {}))
    def forbidden(*a):
        raise AssertionError("must not load a different voice")
    monkeypatch.setattr(assistant, "_stock_conditioning", forbidden)
    def verified(*a, **kw):
        assert kw["fallback_conditioning"] is None
        return np.zeros(2400, np.float32), 1.0, "Hello there", 1, False, 0.9
    monkeypatch.setattr(assistant, "_verified_sentence", verified)
    assert list(assistant._speak_events("Hello there", "en", None, "persona"))


def test_generate_does_not_pretend_to_have_searched(monkeypatch, tmp_path):
    from types import SimpleNamespace
    captured = []
    monkeypatch.setattr(assistant.transcribe, "transcribe", lambda *a, **k: SimpleNamespace(text="Good morning."))
    def stream(messages, **kwargs):
        captured.extend(messages)
        yield "Good morning! How can I help?"
    monkeypatch.setattr(assistant.llm, "stream", stream)
    monkeypatch.setattr(assistant, "_speak_events", lambda *a, **k: iter([]))
    events = list(assistant._generate(assistant.Turn(audio_path="unused"), tmp_path / "input.wav"))
    prompt = captured[0]["content"]
    assert "no browsing or search tool" in prompt
    assert "two or three" in prompt and "Absolutely" in prompt
    assert "not invent studies" in prompt
    assert "listener just heard you say" not in prompt
    assert [e["type"] for e in events] == ["transcript", "reply", "done"]


def test_style_gate_resynthesizes_a_drifted_take_and_keeps_the_closest(monkeypatch):
    """Right words, wrong delivery: a take whose style latent drifts from the persona is
    re-synthesized; if all drift, the closest is used rather than failing the turn."""
    import sys
    import pytest
    torch = pytest.importorskip("torch")          # real tensors: the gate compares style latents
    from contextlib import nullcontext
    sentence = "Paint samples are in aisle twelve."
    reference = torch.ones(1, 32, 4)
    styles = iter([torch.tensor([1.0, 0.2, 0.0, 0.0]), torch.ones(4)])   # cos 0.6 then 1.0

    class Model:
        temperatures = []
        def inference(self, text, lang, latent, embedding, **kw):
            self.temperatures.append(kw["temperature"])
            return {"wav": np.ones(24000 * 2, dtype=np.float32) * 0.1}
        def get_conditioning_latents(self, audio_path):
            return next(styles).view(1, 1, 4).repeat(1, 32, 1), None

    words = [_Word(w, 0.3 + 0.2 * i, 0.45 + 0.2 * i) for i, w in enumerate(sentence.rstrip(".").split())]
    monkeypatch.setattr(assistant.transcribe, "transcribe", lambda *a, **k: _Transcript(words))
    monkeypatch.setattr(assistant.tts, "XTTS_LANG_CODES", {"en": "en"}, raising=False)
    monkeypatch.setattr(assistant, "STYLE_MIN", 0.8)
    model = Model()
    audio, match, heard, takes, fallback, style = assistant._verified_sentence(model, {"gpt_cond_latent": reference, "speaker_embedding": None}, sentence, "en")
    assert takes == 2 and style > 0.99 and not fallback
    assert model.temperatures[0] == assistant.TTS_TEMPERATURE and model.temperatures[1] < model.temperatures[0]
    styles = iter([torch.tensor([1.0, 0.0, 0.0, 0.0])] * 2 + [torch.tensor([1.0, 0.6, 0.0, 0.0])])
    audio, match, heard, takes, fallback, style = assistant._verified_sentence(model, {"gpt_cond_latent": reference, "speaker_embedding": None}, sentence, "en")
    assert takes == 3 and 0.6 < style < 0.8                # all drifted: the closest take, not an error


def test_speakable_text_has_plain_quotes_and_no_dashes():
    from app.api.assistant import speakable
    assert speakable("Best—look for nylon. They don’t fray – ever.") == "Best, look for nylon. They don't fray, ever."


def test_speech_units_keep_the_first_sentence_alone_then_group(monkeypatch):
    from app.api import assistant
    sentences = ["One two three.", "Four five six.", "Seven eight nine.", "Ten eleven twelve."]
    assert assistant.speech_units(sentences, 0) == sentences
    assert assistant.speech_units(sentences, 40) == ["One two three.", "Four five six. Seven eight nine.", "Ten eleven twelve."]
    assert assistant.speech_units(sentences, 40, solo=2) == ["One two three.", "Four five six.", "Seven eight nine. Ten eleven twelve."]
    monkeypatch.setattr(assistant, "TTS_CALM", True)
    assert assistant.speakable("Great question! Is it?") == "Great question. Is it?"


def test_external_engine_takes_are_verified_without_the_xtts_style_gate(monkeypatch):
    from types import SimpleNamespace
    import numpy as np
    from app.api import assistant
    import sys
    from contextlib import nullcontext
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(inference_mode=nullcontext))   # policy only, no model
    calls = []

    def synth(attempt):
        calls.append(attempt)
        return np.full(24000, 0.1, np.float32)

    words = [SimpleNamespace(text=w, start=0.1 + 0.2 * i, end=0.25 + 0.2 * i) for i, w in enumerate(["Paint", "the", "trim."])]
    monkeypatch.setattr(assistant.transcribe, "transcribe", lambda *a, **k: SimpleNamespace(
        text="Paint the trim.", segments=[SimpleNamespace(words=words)]))
    monkeypatch.setattr(assistant, "_style_similarity", lambda *a: (_ for _ in ()).throw(AssertionError("XTTS gate on external take")))
    audio, match, heard, takes, fallback, style = assistant._verified_sentence(None, {}, "Paint the trim.", "en", attempts=2, synth=synth)
    assert calls == [0] and match == 1.0 and style is None and not fallback and len(audio) <= 24000


def test_unsupported_engine_language_is_rejected():
    import pytest
    from fastapi import HTTPException
    from app.api import assistant
    with pytest.raises(HTTPException):
        assistant._check_engine("moss", "ja")
    assistant._check_engine("cosyvoice", "ja")
    assistant._check_engine("xtts", "ja")


def test_store_persona_grounds_the_reply_and_reports_the_named_product(monkeypatch, tmp_path):
    from types import SimpleNamespace
    calls, captured = {}, []

    def heard(*a, **k):
        calls.update(k)
        return SimpleNamespace(text="Where is the bonding primer?")
    monkeypatch.setattr(assistant.transcribe, "transcribe", heard)
    product = {"sku": "100107", "name": "Zinsser Bonding Primer", "size": "1 qt", "price": 19.98, "department": "Paint",
               "aisle": "1", "bay": 10, "location": "aisle 1, bay 10", "stock": 9, "description": "grips glossy surfaces"}
    shop = {"catalog": {"store": {"name": "Hearthstone", "hours": "6-10", "services": []}, "aisles": {"1": "Paint"},
                        "notice": "Simulated store"}, "layout": None}
    from app.api import store
    monkeypatch.setattr(store, "load", lambda store_id: shop if store_id == "demo" else None)
    monkeypatch.setattr(store, "listed", lambda data, query, context: [product])
    monkeypatch.setattr(store, "vocabulary", lambda data: "primer, drywall")
    monkeypatch.setattr(assistant, "_persona", lambda persona_id: {"role": "You are Jeff.", "store": "demo"})

    def stream(messages, **kwargs):
        captured.extend(messages)
        yield "Zinsser Bonding Primer is in aisle 1, bay 10, for $19.98.\nPRODUCTS: 100107"
    monkeypatch.setattr(assistant.llm, "stream", stream)
    monkeypatch.setattr(assistant, "_speak_events", lambda *a, **k: iter([]))
    turn = assistant.Turn(audio_path="unused", persona_id="0" * 32,
                          history=[{"role": "assistant", "content": "Hi, I'm Jeff."}])
    events = list(assistant._generate(turn, tmp_path / "input.wav"))
    assert calls["hotwords"] == "primer, drywall" and calls["initial_prompt"] == "Hi, I'm Jeff."
    assert captured[0]["content"].startswith("You are Jeff.") and "100107 | Zinsser Bonding Primer" in captured[0]["content"]
    reply = next(e for e in events if e["type"] == "reply")
    assert "PRODUCTS" not in reply["text"]
    products = next(e for e in events if e["type"] == "products")
    assert products["items"][0]["location"] == "aisle 1, bay 10" and products["notice"] == "Simulated store"


def test_compound_words_heard_as_one_still_verify():
    from types import SimpleNamespace as W
    words = [W(text=w, start=i * 0.3, end=i * 0.3 + 0.25) for i, w in enumerate(["Where", "is", "the", "lawnmower?"])]
    assert assistant._aligned_span("Where is the lawn mower?", words)[0] == 1.0
    words = [W(text=w, start=i * 0.3, end=i * 0.3 + 0.25) for i, w in enumerate(["Grab", "a", "paint", "brush."])]
    assert assistant._aligned_span("Grab a paintbrush.", words)[0] == 1.0


def test_product_named_by_brand_and_aisle_without_a_sku_line():
    from app.api import assistant
    candidates = [{"sku": "1", "name": "Southwire Outdoor Extension Cord", "brand": "Southwire", "aisle": "9"},
                  {"sku": "2", "name": "Southwire NM-B Electrical Wire 14/2", "brand": "Southwire", "aisle": "9"}]
    _, named = assistant._split_products("Extension cords are in aisle 9, bay 5: the Southwire cord with a lighted end.", candidates)
    assert [p["sku"] for p in named] == ["1"]


def test_product_named_by_kind_at_its_exact_aisle_and_bay():
    from app.api import assistant
    candidates = [{"sku": "1", "name": "Wooster Angled Sash Brush, 2.5 in", "brand": "Wooster", "aisle": "2", "bay": 1},
                  {"sku": "2", "name": "Wooster Microfiber Roller Cover, 1/2 in nap", "brand": "Wooster", "aisle": "2", "bay": 3},
                  {"sku": "3", "name": "ScotchBlue Painter's Tape", "brand": "ScotchBlue", "aisle": "2", "bay": 1}]
    _, named = assistant._split_products("We carry a 2.5-inch angled sash brush in aisle 2, bay 1, and a roller cover in aisle 2, bay 3.", candidates)
    assert [p["sku"] for p in named] == ["1", "2"]


def test_catalog_shorthand_is_spoken_and_checked_the_same_way():
    from app.api import assistant
    assert assistant.speakable("Raid Ant & Roach Killer, 17.5 oz, 20V drill, 2 in brush, 14 in stock") == \
        "Raid Ant and Roach Killer, 17.5 ounces, 20 volt drill, 2 inch brush, 14 in stock"


def test_a_sound_alike_first_word_does_not_sink_a_long_take():
    from types import SimpleNamespace as W
    from app.api import assistant
    heard = "Tri-Raid Ant and Roach Killer, 17.5oz, available in the garden center section G4, bay 2.".split()
    words = [W(text=w, start=0.3 * i, end=0.3 * i + 0.25) for i, w in enumerate(heard)]
    sentence = assistant.speakable("Try Raid Ant & Roach Killer, 17.5 oz, available in the garden center section G4, bay 2.")
    matched, first, last = assistant._aligned_span(sentence, words)
    assert matched >= 0.9 and first == 0.0                       # the sound-alike word's audio is kept
    short = [W(text=w, start=0.3 * i, end=0.3 * i + 0.25) for i, w in enumerate(["Tri", "this", "one."])]
    assert assistant._aligned_span("Try this one.", short)[0] == 0.0     # short sentences stay strict


def test_closest_take_is_spoken_rather_than_dropping_the_reply(monkeypatch):
    import numpy as np
    from types import SimpleNamespace
    from app.api import assistant
    import sys
    from contextlib import nullcontext
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(inference_mode=nullcontext))   # policy only, no model
    texts = iter(["Use the wrong primer here today please.", "Use the zinser primer in aisle one bay nine."])
    last = {}
    def heard(*a, **k):
        if not k.get("hotwords"):                                   # the hinted second listen hears the same take
            last["text"] = next(texts)
        text = last["text"]
        return SimpleNamespace(text=text, segments=[SimpleNamespace(words=[
            SimpleNamespace(text=w, start=0.3 * i, end=0.3 * i + 0.25) for i, w in enumerate(text.split())])])
    monkeypatch.setattr(assistant.transcribe, "transcribe", heard)
    audio, match, _, takes, fallback, _ = assistant._verified_sentence(
        None, {}, "Use the Zinsser primer in aisle one bay nine.", "en", attempts=2, synth=lambda a: np.full(48000, 0.1, np.float32))
    assert 0.6 <= match < 0.9 and takes == 2 and not fallback


def test_sizes_and_prices_read_the_same_way_on_both_sides():
    from app.api import assistant
    assert assistant.spoken_units("a 6x6 inch patch, which is $6.48, or $12") == "a 6 by 6 inch patch, which is 6 dollars 48 cents, or 12 dollars"


def test_spoken_numbers_match_digits_the_recognizer_writes():
    from types import SimpleNamespace as W
    from app.api import assistant
    sentence = assistant.speakable("Try Raid Ant & Roach Killer, 17.5 oz, in section G4, bay 2, priced at seven ninety seven.")
    heard = "Tri-Raid Ant and Roach Killer, 17.5 oz. in Section G4, Bay 2, priced at 797.".split()
    words = [W(text=" " + w, start=0.3 * i, end=0.3 * i + 0.25) for i, w in enumerate(heard)]
    assert assistant._aligned_span(sentence, words)[0] >= 0.9


def test_prices_split_by_the_recognizer_still_match():
    from types import SimpleNamespace as W
    from app.api import assistant
    sentence = "Use a 6 by 6 inch self-adhesive wall patch from aisle 3, bay 3, which is 6 dollars 48 cents."
    heard = ["Use", "a", "6x6", "inch", "self", "-adhesive", "wall", "patch", "from", "Aisle", "3,", "Bay", "3,", "which", "is", "$6", ".48."]
    words = [W(text=w, start=0.3 * i, end=0.3 * i + 0.25) for i, w in enumerate(heard)]
    assert assistant._aligned_span(sentence, words)[0] == 1.0


def test_a_long_first_sentence_is_split_at_a_clause_for_a_quick_start():
    from app.api import assistant
    first = "Try Raid Ant and Roach Killer, 17.5 ounces, available in the garden center section G4, bay 2, for seven ninety seven."
    units = assistant.speech_units([first, "It works indoors and out."], 200, 2)
    assert units[0] == "Try Raid Ant and Roach Killer, 17.5 ounces," and units[1].startswith("available in the garden")
    assert assistant.speech_units(["Short one, really.", "Next."], 200, 2) == ["Short one, really.", "Next."]


def test_long_sentences_are_cut_at_commas():
    from app.api import assistant
    long = ("For larger holes, apply the DAP lightweight spackling in aisle 3, bay 1, then cover it with the USG "
            "fiberglass mesh drywall tape from aisle 3, bay 4, and sand it smooth once it dries completely.")
    pieces = assistant._split_long([long])
    assert len(pieces) > 1 and all(len(p) <= assistant.LONG_UNIT_CHARS for p in pieces)
    assert " ".join(pieces) == long


def test_a_piece_the_engine_cannot_say_falls_back_to_xtts_then_is_skipped(monkeypatch):
    import base64
    import numpy as np
    from app.api import assistant
    monkeypatch.setattr(assistant, "_speaker", lambda voice, persona: (object(), {}))
    monkeypatch.setattr(assistant, "_engine_reference", lambda *a: ("ref.wav", "reference words"))
    monkeypatch.setattr(assistant, "_external_synth", lambda *a: (lambda attempt: None))
    calls = []
    def verified(model, cond, sentence, language, attempts=3, fallback_conditioning=None, synth=None, names=None):
        calls.append((sentence, synth is not None))
        if "second" in sentence:
            raise RuntimeError("check failed")                      # neither engine can say it
        if "first" in sentence and synth is not None:
            raise RuntimeError("check failed")                      # MOSS fails, XTTS succeeds
        return np.zeros(2400, np.float32), 1.0, sentence, 1, False, None
    monkeypatch.setattr(assistant, "_verified_sentence", verified)
    text = ("The first sentence is about patching the wall. The second sentence names the spackling and its aisle. "
            "The third sentence explains how to sand it smooth.")
    events = list(assistant._speak_events(text, "en", None, "0" * 32, engine="moss"))
    spoken = [e["text"] for e in events if e.get("final")]
    assert spoken == ["The first sentence is about patching the wall.", "The third sentence explains how to sand it smooth."]
    assert ("The first sentence is about patching the wall.", False) in calls          # the XTTS retry


def test_reply_cut_by_the_token_limit_ends_on_a_full_sentence():
    from app.api import assistant
    assert assistant._whole_sentences("Use the patch. Then sand it. We also have tape to reinforce the") == "Use the patch. Then sand it."
    assert assistant._whole_sentences("All done.") == "All done."


def test_grouping_never_rebuilds_a_long_piece_and_dimensions_read_as_by():
    from app.api import assistant
    pieces = assistant.speech_units(["One short opener here.", "A second short sentence.",
                                     "For larger holes, apply the spackling in aisle 3, bay 1, then cover it with the mesh tape "
                                     "from aisle 3, bay 4, and sand it smooth once it is completely dry."], 200, 2)
    assert all(len(p) <= assistant.LONG_UNIT_CHARS for p in pieces)
    assert assistant.spoken_units("1.88 in x 300 ft") == "1.88 inch by 300 feet"


def test_recited_sizes_are_dropped_but_spoken_measurements_stay():
    from app.api import assistant
    f = assistant._without_size_asides
    assert f("Use Raid Ant & Roach Killer, 17.5 oz, in section G4, bay 2.") == "Use Raid Ant & Roach Killer, in section G4, bay 2."
    assert f("Start with the Fluidmaster supply line, 3/8 x 20 inch, in aisle 11.") == "Start with the Fluidmaster supply line, in aisle 11."
    assert f("It covers holes up to five inches, so press it on firmly.") == "It covers holes up to five inches, so press it on firmly."
    assert f("Cut it to 6 inches, then sand.") == "Cut it to 6 inches, then sand."


def test_a_grouped_piece_that_stops_early_is_retried_sentence_by_sentence(monkeypatch):
    import numpy as np
    from app.api import assistant
    monkeypatch.setattr(assistant, "_speaker", lambda voice, persona: (object(), {}))
    monkeypatch.setattr(assistant, "_stock_conditioning", lambda model: None)
    def verified(model, cond, sentence, language, attempts=3, fallback_conditioning=None, synth=None, names=None):
        if sentence.count(".") > 1:
            raise RuntimeError("the take stopped after the first sentence")
        return np.zeros(2400, np.float32), 1.0, sentence, 1, False, None
    monkeypatch.setattr(assistant, "_verified_sentence", verified)
    monkeypatch.setattr(assistant, "TTS_GROUP_CHARS", 200)
    text = ("Start by cleaning the edges of the hole. Let it dry, then sand smooth. "
            "For larger holes, use a repair kit instead. Prime the patch before painting it.")
    spoken = [e["text"] for e in assistant._speak_events(text, "en", None, "0" * 32) if e.get("final")]
    assert " ".join(spoken) == text


def test_a_sentence_the_models_end_early_is_said_as_two_clauses(monkeypatch):
    import numpy as np
    from app.api import assistant
    monkeypatch.setattr(assistant, "_speaker", lambda voice, persona: (object(), {}))
    monkeypatch.setattr(assistant, "_stock_conditioning", lambda model: None)
    sentence = "It's effective for both ants and roaches and works on lawns and around foundations."
    def verified(model, cond, text, language, attempts=3, fallback_conditioning=None, synth=None, names=None):
        if text == sentence:
            raise RuntimeError("stopped after 'roaches'")
        return np.zeros(2400, np.float32), 1.0, text, 1, False, None
    monkeypatch.setattr(assistant, "_verified_sentence", verified)
    spoken = [e["text"] for e in assistant._speak_events(sentence, "en", None, "0" * 32) if e.get("final")]
    assert len(spoken) == 2 and spoken[0].endswith(",") and " ".join(spoken).replace(",", "") == sentence.replace(",", "")


def test_respelled_names_are_said_as_written_and_heard_as_either_spelling():
    from types import SimpleNamespace as W
    from app.api.assistant import _aligned_span, _name_tokens, respell
    pron = {"Seamus": "Shaymus"}
    said = respell("Hi, I'm AI Seamus Jones with Dell. How can I help?", pron)
    assert said == "Hi, I'm AI Shaymus Jones with Dell. How can I help?"
    names = _name_tokens(pron)
    for spelling in ("Seamus", "Shamus", "Shaymus"):
        words = [W(text=t, start=i * 0.3, end=i * 0.3 + 0.25) for i, t in
                 enumerate(f"Hi, I'm AI {spelling} Jones with Dell. How can I help?".split())]
        assert _aligned_span(said, words, names)[0] == 1.0, spelling
    wrong = [W(text=t, start=i * 0.3, end=i * 0.3 + 0.25) for i, t in enumerate("Hi, I'm AI James Jones with Dell. How can I help?".split())]
    assert _aligned_span(said, wrong, names)[0] < 1.0
    assert respell("no names here", None) == "no names here"


def test_model_numbers_are_said_the_way_people_say_them():
    from app.api.assistant import spoken_units
    assert spoken_units("the PowerEdge XE9680L") == "the PowerEdge X E ninety-six eighty L"
    assert spoken_units("an R770 or R6725") == "an R seven seventy or R sixty-seven twenty-five"
    assert spoken_units("GB300 and B200 with MI355X") == "G B three hundred and B two hundred with M I three fifty-five X"
    assert spoken_units("PowerStore 5200T, EPYC 9005, XR4000") == "PowerStore fifty-two hundred T, Epic ninety oh five, X R four thousand"
    assert spoken_units("128GB of memory and a 1100W supply") == "128GB of memory and a 1100 watt supply"
    assert spoken_units("in 2026 we had 300 units") == "in 2026 we had 300 units"     # plain numbers untouched


def test_recognizer_loops_are_detected_and_codes_need_no_space():
    from types import SimpleNamespace as W
    from app.api.assistant import _aligned_span, _looping, spoken_units
    assert _looping("PowerEdge XE6720, PowerEdge XE6720, PowerEdge XE6720, PowerEdge XE6720,")
    assert not _looping("What GPUs are available in the XE7740?")
    assert not _looping("very very good")                         # twice is speech, not a loop
    assert spoken_units("the RTX PRO 6000 Blackwell") == "the RTX Pro 6000 Blackwell"
    assert spoken_units("NVIDIA RTX PRO 6000 BLACKWELL SERVER EDITION GPUs") == "NVIDIA RTX Pro 6000 Blackwell Server Edition GPUs"
    words = [W(text=t, start=i * 0.3, end=i * 0.3 + 0.25) for i, t in enumerate("were up to 16 single-wide GPUs.".split())]
    assert _aligned_span("or up to 16 single-wide GPUs.", words)[0] >= 0.9
    wrong = [W(text=t, start=i * 0.3, end=i * 0.3 + 0.25) for i, t in enumerate("elephant up to 16 single-wide GPUs.".split())]
    assert _aligned_span("or up to 16 single-wide GPUs.", wrong)[0] == 0.0


def test_take_time_limit_counts_acronyms_and_numbers_as_spoken():
    from app.api.assistant import _spoken_chars
    piece = "including the NVIDIA RTX Pro 6000 Blackwell Server Edition, or up to 16 single-wide GPUs."
    assert 0.09 * _spoken_chars(piece) + 1.5 > 10.7               # MOSS said it correctly in 10.2-10.7 s
    plain = "Let me think about what will work best for that."
    assert _spoken_chars(plain) == len(plain)                     # ordinary words unchanged


def test_a_soft_hmm_the_recognizer_drops_still_counts():
    from types import SimpleNamespace as W
    from app.api.assistant import _aligned_span
    words = [W(text=t, start=i * 0.3, end=i * 0.3 + 0.25) for i, t in enumerate("Let me think that through.".split())]
    assert _aligned_span("Hmm, let me think that through.", words)[0] >= 0.9
    assert _aligned_span("So, let me think that through.", words)[0] == 0.0     # other dropped words still fail


def test_processor_series_and_ratios_are_said_as_people_say_them():
    from app.api.assistant import spoken_units
    assert spoken_units("AMD EPYC 9005 processors") == "AMD Epic ninety oh five processors"
    assert spoken_units("a 6:1 data reduction guarantee") == "a 6 to 1 data reduction guarantee"
    assert spoken_units("meet at 10:30") == "meet at 10:30"


def test_takes_end_before_a_breath_and_odd_pauses_are_found():
    import numpy as np
    from types import SimpleNamespace as W
    from app.api.assistant import SAMPLE_RATE, _breath_trim, _tighten_pauses
    rate = SAMPLE_RATE
    audio = np.zeros(int(3 * rate), np.float32)
    audio[int(0.5 * rate): int(2.0 * rate)] = 0.2              # speech 0.5-2.0 s
    audio[int(2.1 * rate): int(2.25 * rate)] = 0.02            # a breath after a 0.1 s gap
    start, end = _breath_trim(audio, 0.55, 1.95)
    assert end / rate < 2.1 and end / rate >= 2.0               # stops in the gap, before the breath
    assert 0.4 <= start / rate <= 0.5
    talk = np.zeros(int(1.6 * rate), np.float32)
    talk[: int(0.2 * rate)] = 0.2; talk[int(0.6 * rate): int(1.6 * rate)] = 0.2       # 0.4 s silence after "Let"
    words = [W(text="Let", start=0.0, end=0.2), W(text="me", start=0.6, end=0.9), W(text="think.", start=0.95, end=1.6)]
    tight, removed = _tighten_pauses(talk, words)
    assert 0.13 <= removed <= 0.16 and abs(len(tight) / rate - (1.6 - removed)) < 0.02          # 0.40 s kept to 0.25 s
    assert np.abs(tight[: int(0.15 * rate)]).min() > 0.1                       # speech untouched
    words[0] = W(text="Okay,", start=0.0, end=0.2)
    assert _tighten_pauses(talk, words)[1] == 0.0                               # 0.4 s after a comma is kept


def test_moss_pieces_are_made_in_parallel_and_played_in_order(monkeypatch):
    import threading
    import time
    import numpy as np
    from app.api import assistant
    monkeypatch.setattr(assistant, "_speaker", lambda voice, persona: (object(), {}))
    monkeypatch.setattr(assistant, "_engine_reference", lambda *a: ("ref.wav", "reference words"))
    monkeypatch.setattr(assistant, "_persona", lambda pid: {})
    monkeypatch.setattr(assistant, "_MOSS_POOL", assistant._MossPool(["http://a", "http://b"]))
    active, peak, lock = [0], [0], threading.Lock()

    def verified(model, cond, sentence, language, attempts=3, fallback_conditioning=None, synth=None, names=None):
        with lock:
            active[0] += 1; peak[0] = max(peak[0], active[0])
        time.sleep(0.15 if sentence.startswith("First") else 0.05)      # the first piece is slowest
        with lock:
            active[0] -= 1
        return np.zeros(2400, np.float32), 1.0, sentence, 1, False, None

    monkeypatch.setattr(assistant, "_verified_sentence", verified)
    monkeypatch.setattr(assistant, "_external_synth", lambda *a: (lambda attempt: None))
    parts = ["First sentence is here and it runs long enough to stand alone as its own piece of speech today.",
             "Second one follows with more than enough words in it to be synthesized as a separate unit too.",
             "Third and last one closes the reply with a final thought that is also long enough to stand alone."]
    said = [e["text"] for e in assistant._speak_events(" ".join(parts), "en", None, "a" * 32, engine="moss") if e.get("final")]
    assert said == parts
    assert peak[0] == 2                                               # two replicas, two at once
