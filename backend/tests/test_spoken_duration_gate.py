import json
import importlib.util
from pathlib import Path
from unittest.mock import MagicMock
import pytest
from app.config import settings
from app.pipeline import duration_gate as gate, quality, tts


def activity(seconds, intervals):
    return {'seconds':seconds,'intervals':[{'start':a,'end':b} for a,b in intervals]}


def test_eight_second_file_with_five_second_speech_fails():
    source=activity(8,[(0,8)])
    target=activity(8,[(0,5)])
    result=gate.assess(source,target)
    assert not result['passed'] and result['finish_error_seconds']==-3
    assert result['target']['span_seconds']==5


def test_same_file_lengths_with_added_dead_space_fail():
    result=gate.assess(activity(8,[(0,8)]),activity(8,[(0,2),(5,8)]))
    assert not result['passed'] and result['added_pause_seconds']==3
    assert result['violations']['finish']==0 and result['violations']['long_pause']>0


def test_original_thinking_pauses_are_preserved():
    source=activity(8,[(0,2),(5,8)])
    result=gate.assess(source,activity(8,[(0,2),(5,8)]))
    assert result['passed'] and result['added_pause_seconds']==0


def test_fitting_rechecks_actual_placement_and_speed():
    source=activity(2,[(.1,2)])
    target=activity(2.5,[(.125,2.5)])
    assert gate.assess(source,target,time_factor=1.25)['passed']
    assert not gate.assess(source,target,onset_shift=1)['passed']


def test_silent_source_is_not_a_license_to_invent_speech():
    with pytest.raises(ValueError,match='No source speech'):gate.assess(activity(8,[]),activity(8,[(0,8)]))
    assert not gate.assess(activity(8,[(0,8)]),activity(8,[]))['passed']


def test_short_names_and_questions_are_checked():
    assert not gate.assess(activity(1.8,[(.1,1.8)]),activity(1.8,[(0,.9)]))['passed']


def test_retry_uses_actual_active_duration_and_keeps_best_verified_take(tmp_path,monkeypatch):
    path=tmp_path/'take.wav';path.write_text('padded draft')
    source=activity(8,[(0,8)])
    observed={'padded draft':activity(8,[(0,5)]),'natural draft':activity(5,[(0,5)]),
        'full faithful draft':activity(8,[(0,7.8)])}
    measure=lambda p:observed[p.read_text()]
    def generate(text,out):
        out.write_text('natural draft' if text=='draft' else text)
        return observed[out.read_text()]['seconds']
    calls=[]
    def rewrite(text,src,lang,target,seconds,glossary,**kwargs):
        calls.append((text,src,target,seconds,kwargs))
        return 'full faithful draft'
    monkeypatch.setattr(quality,'rewrite_for_duration',rewrite)
    result=gate.fit(path,'draft','Full source','es',source,measure,generate)
    assert result[0]=='full faithful draft' and path.read_text()=='full faithful draft'
    assert result[1]['passed'] and len(result[2])==2
    assert calls[0][2:4]==(8,5)
    assert calls[0][4]['timing_feedback']['finish_error_seconds']==-3


def test_rejected_candidate_cannot_replace_verified_original(tmp_path,monkeypatch):
    path=tmp_path/'take.wav';path.write_text('original')
    monkeypatch.setattr(settings,'tts_spoken_timing_retries',1)
    def generate(text,out):
        out.write_text('wrong content');raise tts.TTSError('Content verification failed')
    result=gate.fit(path,'original','source','es',activity(8,[(0,8)]),lambda p:activity(8,[(0,5)]),generate)
    assert path.read_text()=='original' and result[0]=='original'
    assert result[2][0]['accepted'] is False
    assert not list(tmp_path.glob('*.spoken-fit-*.wav'))


def test_overshot_candidate_informs_next_rewrite_without_replacing_best(tmp_path,monkeypatch):
    path=tmp_path/'take.wav';path.write_text('original')
    times={'original':5,'long draft':12,'matched draft':7.8}
    def measure(p):
        d=times[p.read_text()];return activity(d,[(0,d)])
    def generate(text,out):out.write_text(text);return times[text]
    replies=iter(['long draft','matched draft']);calls=[]
    def rewrite(text,source,lang,target,measured,*a,**kw):
        calls.append((text,measured));return next(replies)
    monkeypatch.setattr(quality,'rewrite_for_duration',rewrite)
    result=gate.fit(path,'original','source','es',activity(8,[(0,8)]),measure,generate)
    assert calls==[('original',5),('long draft',12)]
    assert result[0]=='matched draft' and result[1]['passed']
    assert not result[2][1]['accepted'] and result[2][2]['accepted']


def test_gpu_activity_evidence_cached_and_cpu_rejected(tmp_path,monkeypatch):
    path=tmp_path/'audio.wav';path.write_bytes(b'unchanged waveform')
    from app.pipeline.speech_candidates import sha256
    record={**activity(8,[(0,8)]),'policy':gate.ACTIVITY_POLICY,'revision':gate.VAD_REVISION,
        'model_sha256':gate.VAD_SHA256,'audio_sha256':sha256(path),'start_seconds':0.,'end_seconds':8.,
        'devices':{'vad':'cuda','resampler':'cuda'},'cpu_offload':False}
    calls=[]
    response=MagicMock();response.__enter__.return_value.read.side_effect=lambda:json.dumps(record).encode()
    def urlopen(*a,**kw):calls.append(a);return response
    monkeypatch.setattr(gate.urllib.request,'urlopen',urlopen)
    assert gate.activity(tmp_path/'cache',path)==record
    assert gate.activity(tmp_path/'cache',path)==record and len(calls)==1
    path.write_bytes(b'changed waveform')
    record['audio_sha256']=sha256(path);record['cpu_offload']=True
    with pytest.raises(RuntimeError,match='incompatible GPU'):gate.activity(tmp_path/'cache',path)


def test_activity_hysteresis_is_repeatable_and_ignores_short_click():
    file=Path(__file__).resolve().parents[2]/'services/speech-qc/app/activity.py'
    spec=importlib.util.spec_from_file_location('activity_model_test',file)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    assert module.intervals([.9]+[.1]*8,.288)==[]
    measured=module.intervals([.9]*10+[.1]*10+[.9]*10,.96)
    assert len(measured)==2 and measured[0]['end']<measured[1]['start']


@pytest.mark.parametrize('repair', [True,False])
def test_pipeline_enforces_spoken_gate_and_uses_absolute_source_clock(tmp_path,monkeypatch,repair):
    monkeypatch.setattr(settings,'tts_speech_qc_enabled',True)
    monkeypatch.setattr(settings,'tts_activity_timing_enabled',True)
    monkeypatch.setattr(settings,'device','cpu')
    monkeypatch.setattr(tts,'_probe_duration',lambda p:8.)
    monkeypatch.setattr(tts,'take_score',lambda *a:0.)
    monkeypatch.setattr(tts,'_assemble_timeline',lambda *a:None)
    monkeypatch.setattr(tts,'_select_f5_reference',lambda ref,segs,work:(ref,'source speaker'))
    ref=tmp_path/'source.wav';ref.write_text('source')
    clocks=[]
    def measured(cache,path,start=0,end=None):
        if path==ref:
            clocks.append((start,end));return activity(8,[(0,8)])
        return activity(8,[(0,7.8 if path.read_text()=='Faithful full words.' else 5)])
    monkeypatch.setattr(gate,'activity',measured)
    from app.pipeline import speech_candidates as bank
    def select(root,key,out,text,*args,**kw):
        out.write_text(text);return {'policy':bank.POLICY,'selected':0}
    monkeypatch.setattr(bank,'select',select)
    monkeypatch.setattr(bank,'verify',lambda *a:{'passed':True,'review_required':False})
    def rewrite(*a,**kw):
        if repair:return 'Faithful full words.'
        raise ValueError('No faithful expansion')
    monkeypatch.setattr(quality,'rewrite_for_duration',rewrite)
    segment={'start':2.,'end':10.,'text':'Short wording.','source_text':'Full source meaning.','speaker':'unseen'}
    out=tmp_path/'audio.wav'
    args=([segment],[segment],ref,'es',out)
    kwargs={'backend':'moss','source_duration_seconds':12.,'options':{'translation_profile':'quality','source_offset_seconds':10}}
    if repair:
        tts._synthesize_per_segment(*args,**kwargs)
        row=json.loads(out.with_suffix('.timing.json').read_text())[0]
        assert row['timing_gate']['passed'] and row['early_finish_seconds']==.2
        assert row['text']=='Faithful full words.' and segment['original_text']=='Short wording.'
        assert segment['source_text']=='Full source meaning.'
        assert len(row['duration_adaptation'])==2
    else:
        monkeypatch.setattr(settings,'delivery_gate_strict',True)
        with pytest.raises(tts.TTSError,match='spoken timing failed'):tts._synthesize_per_segment(*args,**kwargs)
        evidence=tmp_path/'segments/segment-0.timing-review.json'
        assert evidence.exists() and json.loads(evidence.read_text())['timing_gate']['passed'] is False
    # First the line-end measurement, from the line's start to the end of the recording, then the line itself.
    assert clocks==[(12.,22.),(12.,20.)]


def test_final_export_rechecks_timing_even_when_all_words_match(tmp_path,monkeypatch):
    import numpy as np
    import soundfile as sf
    from app.pipeline import delivery_review, speech_candidates
    source=activity(3,[(0,3)])
    row={'spoken_start':0.,'source_start':0.,'speech_seconds':3.,'text':'Complete words.',
        'source_activity':source,'timing_gate':{'passed':True}}
    (tmp_path/'quality_report.json').write_text(json.dumps({'speech_timing':[row]}))
    (tmp_path/'translation.json').write_text(json.dumps({'target_language':'en'}))
    sf.write(tmp_path/'delivery_audio.wav',np.zeros(3*24000),24000)
    final=tmp_path/'final.mp4';final.write_bytes(b'final encode')
    monkeypatch.setattr(delivery_review.subprocess,'run',lambda *a,**kw:None)
    monkeypatch.setattr(delivery_review,'video_packets',lambda p:{'seconds':3,'fps':25,'frames':75})
    monkeypatch.setattr(speech_candidates,'verify',lambda *a:{'passed':True,'review_required':False,'whisper':{'matched':True}})
    monkeypatch.setattr(gate,'activity',lambda *a:activity(3,[(0,1)]))
    monkeypatch.setattr(settings,'delivery_gate_strict',True)
    with pytest.raises(RuntimeError,match='timing failures'):delivery_review.review(tmp_path,final)
    result=json.loads((tmp_path/'delivery_review.json').read_text())
    assert result['content_failed_lines']==0 and result['timing_failed_lines']==1


def test_planner_enforces_each_spoken_deadline_despite_later_free_space():
    starts=[0.,7.9,15.2];durations=[7.52,7.52,9.52];ends=[7.9,15.2,25.2]
    legacy=tts._plan_timeline(starts,durations,ends,[1.3]*3,26)
    assert legacy[1]==[1.,1.,1.]
    positions,factors=tts._plan_timeline(starts,durations,ends,[1.3]*3,26,hard_deadlines=True,max_drift=.5)
    assert factors[1]>1. and all(p+d/f<=end+1e-6 for p,d,f,end in zip(positions,durations,factors,ends))
    assert positions[2]==pytest.approx(15.2,abs=1.1e-6)


def test_timing_deadline_failure_is_not_relaxed_by_long_video_tail():
    assert tts._plan_timeline([0.],[12.],[8.],[1.3],120,hard_deadlines=True) is None
