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
    reviewed = json.loads(calls[1][1]["content"])
    assert reviewed["translation"] == result and "candidate" not in reviewed
    assert len(calls) == 2


@pytest.mark.parametrize("decision", ['{"equivalent":false,"issues":["changed claim"]}', '{"equivalent":"true","issues":[]}', '```json\n{}\n```', '{"equivalent":true}', '[]', 'null'])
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


def test_small_native_pace_adjustment_keeps_words_and_source_pause(tmp_path, monkeypatch):
    path=tmp_path/'take.wav';path.write_bytes(b'original')
    monkeypatch.setattr(tts.settings,'tts_duration_retries',1)
    def no_rewrite(*args):
        raise ValueError('no faithful expansion')
    monkeypatch.setattr(quality,'rewrite_for_duration',no_rewrite)
    speeds=[]
    def generate(text,out,speed=1):
        speeds.append(speed);out.write_bytes(b'verified slower')
        return 4.75
    result=tts._match_short_take(path,'same words','source','es',5,4.25,generate,{},lambda *a:0,8)
    assert result[:3] == ('same words',4.75,.9)
    assert speeds == [.9] and path.read_bytes() == b'verified slower'


def test_complete_synthesis_records_adaptation_and_actual_caption_times(tmp_path, monkeypatch):
    import shutil
    from app.config import settings
    monkeypatch.setattr(settings,'device','cpu')
    monkeypatch.setattr(settings,'tts_segment_retries',0)
    monkeypatch.setattr(settings,'tts_duration_retries',1)
    monkeypatch.setattr(tts,'_select_reference',lambda *a:None)
    monkeypatch.setattr(tts,'_trim_tail_via_whisper',lambda *a:True)
    monkeypatch.setattr(tts,'_trim_to_speech',lambda *a:None)
    monkeypatch.setattr(tts,'_compress_pauses',lambda *a:None)
    monkeypatch.setattr(tts,'take_score',lambda *a:0)
    monkeypatch.setattr(quality,'rewrite_for_duration',lambda *a:'Faithful longer words for the new spoken translation.')
    durations={}
    def generate(text,ref,lang,path,**kwargs):
        durations[path] = 7.4 if text.startswith('Faithful') else 4
        path.write_text(text)
    monkeypatch.setattr(tts,'_xtts_to_file',generate)
    monkeypatch.setattr(tts,'_probe_duration',lambda path:durations[path])
    original_copy=shutil.copyfile
    def copy(src,dst,*args,**kwargs):
        original_copy(src,dst,*args,**kwargs)
        durations[dst]=durations[src]
    monkeypatch.setattr(shutil,'copyfile',copy)
    monkeypatch.setattr(tts,'_assemble_timeline',lambda *a:None)
    ref=tmp_path/'ref.wav';ref.write_bytes(b'reference')
    segments=[dict(start=2,end=10,text='A shorter version of the translated sentence.',source_text='The unchanged original English sentence.')]
    out=tmp_path/'out.wav'
    tts._synthesize_per_segment(segments,segments,ref,'es',out,options={'translation_profile':'quality'},source_duration_seconds=12)
    row=json.loads(out.with_suffix('.timing.json').read_text())[0]
    assert row['speech_seconds']==7.4 and row['duration_ratio']==.925
    assert row['early_finish_seconds']==.6 and row['slot_end']==12
    assert segments[0]['spoken_start']==2 and segments[0]['spoken_end']==9.4
    assert segments[0]['original_text']=='A shorter version of the translated sentence.'
    assert segments[0]['source_text']=='The unchanged original English sentence.'


def test_overshot_candidate_drives_next_measured_rewrite(tmp_path, monkeypatch):
    path=tmp_path/'take.wav';path.write_bytes(b'original')
    monkeypatch.setattr(tts.settings,'tts_duration_retries',2)
    feedback=[]
    def rewrite(text,source,language,target,measured,glossary):
        feedback.append((text,measured))
        return ['fuller but too long','shortened fuller wording'][len(feedback)-1]
    monkeypatch.setattr(quality,'rewrite_for_duration',rewrite)
    durations=iter([8.8,6.8])
    def generate(text,out,speed=1):
        out.write_text(text);return next(durations)
    result=tts._match_short_take(path,'draft','source','es',7,5,generate,{},lambda *a:0,7)
    assert feedback == [('draft',5),('fuller but too long',8.8)]
    assert result[:3] == ('shortened fuller wording',6.8,1)
    assert [a['accepted'] for a in result[3]] == [False,True]


def test_uncertain_adaptation_gets_wider_asr_without_relaxing_decision(monkeypatch):
    calls=[]
    def verify(path,language,text,**kwargs):
        calls.append(kwargs.get('beam_size',1))
        return True if kwargs.get('beam_size')==5 else None
    monkeypatch.setattr(tts,'_trim_tail_via_whisper',verify)
    assert tts._verify_duration_take(None,'es','complete utterance') is True
    assert calls == [1,5]
    monkeypatch.setattr(tts,'_trim_tail_via_whisper',lambda *a,**kw:False)
    assert tts._verify_duration_take(None,'es','wrong utterance') is False


def test_unverified_audio_can_inform_duration_but_never_be_published(tmp_path, monkeypatch):
    path=tmp_path/'take.wav';path.write_bytes(b'original')
    monkeypatch.setattr(tts.settings,'tts_duration_retries',2)
    monkeypatch.setattr(tts,'_probe_duration',lambda *a:8.8)
    feedback=[]
    def rewrite(text,source,language,target,measured,glossary):
        feedback.append((text,measured))
        return ['unverified long draft','verified shorter draft'][len(feedback)-1]
    monkeypatch.setattr(quality,'rewrite_for_duration',rewrite)
    def generate(text,out,speed=1):
        out.write_text(text)
        return None if text.startswith('unverified') else 6.8
    result=tts._match_short_take(path,'draft','source','es',7,5,generate,{},lambda *a:0,7)
    assert feedback == [('draft',5),('unverified long draft',8.8)]
    assert result[0] == 'verified shorter draft' and path.read_text()==result[0]
    assert result[3][0]['accepted'] is False and result[3][0]['seconds'] is None
