import json
import pytest
from app.pipeline import quality, tts, streaming
from app.api.studio import subtitles


def test_duration_rewrite_preserves_meaning_and_uses_measured_feedback(monkeypatch):
    calls = []
    replies = iter(["Queremos proteger nuestros propios datos y controlar nuestros costos.", '{"equivalent":true,"issues":[]}'])
    monkeypatch.setattr(quality.llm, "configured", lambda: True)
    def chat(messages, **kwargs):
        calls.append(messages)
        return next(replies)
    monkeypatch.setattr(quality.llm, "chat", chat)
    result = quality.rewrite_for_duration("Protegemos datos y costos.", "We want to protect our data and control our costs.", "es", 7, 4)
    assert "nuestros" in result
    assert json.loads(calls[0][1]["content"])["measured_seconds"] == 4
    assert len(calls) == 2


@pytest.mark.parametrize("decision", ['{"equivalent":false,"issues":["changed claim"]}', '{"equivalent":"true","issues":[]}', '```json\n{}\n```', '{"equivalent":true}'])
def test_uncertain_meaning_never_reaches_tts(monkeypatch, decision):
    monkeypatch.setattr(quality.llm, "configured", lambda: True)
    replies=iter(["No queremos compartir nuestros datos privados.", decision])
    monkeypatch.setattr(quality.llm,"chat", lambda *a,**kw:next(replies))
    with pytest.raises(ValueError):
        quality.rewrite_for_duration("Datos privados.", "We do not want to share our private data.", "es", 6, 2)


def test_fit_keeps_best_measured_verified_audio(tmp_path, monkeypatch):
    path=tmp_path/"take.wav";path.write_bytes(b"original")
    monkeypatch.setattr(tts.settings,"tts_duration_retries",2)
    values=iter(["faithful fuller wording", "longer but too long"])
    monkeypatch.setattr(quality,"rewrite_for_duration",lambda *a:next(values))
    durations=iter([6.2,9])
    def generate(text,out,speed=1):
        out.write_text(text)
        return next(durations)
    text,seconds,speed,audit=tts._match_short_take(path,"draft","source","es",8,5,generate,{},lambda *a:0,8)
    assert text == "faithful fuller wording" and seconds == 6.2
    assert path.read_text() == text
    assert [a["accepted"] for a in audit] == [True,False]


def test_fit_rejects_incomplete_asr_and_retains_original(tmp_path,monkeypatch):
    path=tmp_path/"take.wav";path.write_bytes(b"original")
    monkeypatch.setattr(tts.settings,"tts_duration_retries",1)
    monkeypatch.setattr(quality,"rewrite_for_duration",lambda *a:"faithful words")
    text,seconds,speed,audit=tts._match_short_take(path,"draft","source","es",8,4,lambda *a:None,{},lambda *a:0,8)
    assert path.read_bytes() == b"original" and text == "draft" and seconds == 4
    assert audit[0]["accepted"] is False


def test_source_pause_is_not_filled_and_short_mismatch_needs_no_calls(tmp_path):
    path=tmp_path/"take.wav";path.write_bytes(b"original")
    def unexpected(*a):
        pytest.fail("Already matched take must not be adapted")
    result=tts._match_short_take(path,"draft","source","es",5,4.7,unexpected,{},unexpected,8)
    assert result[:3] == ("draft",4.7,None) and result[3] == []


def test_continuity_spans_cross_pause_but_never_cross_speaker():
    segments=[dict(start=80,end=91.92,speaker="S1"),dict(start=94.51,end=98.95,speaker="S1"),dict(start=99,end=101,speaker="S0")]
    spans=streaming.speech_spans(segments,105,gap=3)
    assert spans[0].segments == [0,1] and spans[1].segments == [2]


def test_actual_spoken_words_and_times_reach_subtitles():
    doc={"segments":[dict(start=10,end=18,text="draft")]} 
    streaming._apply_spoken_timings(streaming.Span(0,9.8,18.2,[0]),doc,[dict(text="adapted spoken words",placed_start=.2,speech_seconds=7.5)])
    seg=doc["segments"][0]
    assert seg["original_text"] == "draft" and seg["start"] == 10 and seg["end"] == 18
    exported=subtitles(doc["segments"],"srt")
    assert "adapted spoken words" in exported and "00:00:17,500" in exported
