import json
from pathlib import Path
import pytest
from app.config import settings
from app.pipeline import speech_quality as qc, speech_candidates as bank
import numpy as np
import soundfile as sf

def wave(path):
    sf.write(path,.1*np.sin(np.arange(24000)*.03),24000,subtype="PCM_24")


def metric(**updates):
    result={'policy':qc.ENGINE_POLICY,'mos_model_sha256':qc.MOS_SHA,'pitch_model_sha256':qc.PITCH_SHA,
        'audio_sha256':'a'*64,'start_seconds':0.,'end_seconds':2.,'seconds':2.,
        'estimated_mos':3.,'mos_supported_language':'en','mos_is_human_rating':False,
        'pitch':{'p10_hz':110.,'median_hz':130.,'p90_hz':170.,'flat_pitch_seconds':.1,'voiced_seconds':1.},
        'repetition':{'repeat_fraction':0.,'repeat_lag_seconds':0.},
        'clipping_fraction':0.,'click_fraction':0.,'devices':qc.DEVICES,'cpu_offload':False}
    result.update(updates);return result


def activity(pause=0.):
    return {'intervals':[{'start':0.,'end':.8},{'start':.8+pause,'end':2.}]}


def test_sustained_pitch_requires_source_difference_and_register_change():
    s=metric();t=metric();t['pitch'].update(flat_pitch_seconds=.4,median_hz=185)
    assert qc.assess(s,t,activity(),activity(),'es')['reasons']==['unexpected_sustained_pitch']
    s['pitch']['flat_pitch_seconds']=.35
    assert qc.assess(s,t,activity(),activity(),'es')['passed']
    s=metric();t['pitch']['median_hz']=140
    assert qc.assess(s,t,activity(),activity(),'es')['passed']
    t['pitch'].update(median_hz=185,flat_pitch_seconds=.15)
    assert qc.assess(s,t,activity(),activity(),'es')['passed']  # ordinary rising question


def test_short_phrase_interruptions_preserve_source_pauses():
    s,t=metric(),metric()
    assert 'unexpected_phrase_interruption' in qc.assess(s,t,activity(.1),activity(.65),'es')['reasons']
    assert qc.assess(s,t,activity(.65),activity(.65),'es')['passed']
    t['seconds']=12.
    assert qc.assess(s,t,activity(.1),activity(.65),'es')['passed']


def test_mos_does_not_certify_spanish_or_reject_accepted_delivery():
    s=metric();t=metric(estimated_mos=1.)
    result=qc.assess(s,t,activity(),activity(),'es')
    assert result['passed'] and result['mos_advisory_only'] and not result['mos_language_supported']
    assert not result['perceptual_quality_certified']


@pytest.mark.parametrize('field,value,reason',[
    ('clipping_fraction',.01,'clipping'),('click_fraction',.002,'clicks'),
    ('repetition',{'repeat_fraction':.15,'repeat_lag_seconds':.1},'repeated_waveform_blocks')])
def test_signal_faults_compared_with_source(field,value,reason):
    s,t=metric(),metric(**{field:value})
    assert reason in qc.assess(s,t,activity(),activity(),'en')['reasons']
    s[field]=value
    assert qc.assess(s,t,activity(),activity(),'en')['passed']


def test_low_voicing_flags_uncertainty():
    s,t=metric(),metric();t['pitch']['voiced_seconds']=.2
    result=qc.assess(s,t,activity(),activity(),'en')
    assert result['passed'] and result['review_required'] and not result['pitch_confidence_sufficient']


@pytest.mark.parametrize('change',[
    {'estimated_mos':float('nan')},{'cpu_offload':True},{'devices':{'mos':'cpu'}},
    {'audio_sha256':'wrong'},{'pitch_model_sha256':'wrong'},{'end_seconds':2.5},
    {'repetition':{'repeat_fraction':float('nan'),'repeat_lag_seconds':.1}},
    {'pitch':{'p10_hz':110,'median_hz':130,'p90_hz':170,'flat_pitch_seconds':2,'voiced_seconds':1}}])
def test_gpu_evidence_rejects_invalid_values_and_identity(change):
    assert qc.valid(metric(),'a'*64,0.,2.)
    assert not qc.valid(metric(**change),'a'*64,0.,2.)


def setup_bank(tmp_path,monkeypatch):
    ref=tmp_path/'ref.wav';wave(ref)
    monkeypatch.setattr(bank,'verify',lambda *a:{'policy':bank.VERIFICATION_POLICY,'passed':True,'review_required':False})
    calls=[]
    def generate(text,path,seed,**kwargs):
        calls.append(kwargs);wave(path);return kwargs
    return ref,calls,generate


def test_quality_retries_have_separate_cache_and_keep_words(tmp_path,monkeypatch):
    ref,calls,generate=setup_bank(tmp_path,monkeypatch)
    def evaluate(path):
        good=path.name.startswith('delivery')
        return {'assessment':{'passed':good,'retry_recommended':not good},'timing_passed':good}
    args=(tmp_path/'bank','key',tmp_path/'out.wav','Una frase completa.','es',ref,generate,lambda p:0.)
    result=bank.select(*args,quality=True,evaluate=evaluate)
    assert len(calls)==4 and calls[-1]['repair_delivery']
    assert result['selected']==3 and result['automatic_quality_retries']==1
    assert result['candidates'][3]['file']=='delivery-03.wav'
    assert all(r['text']=='Una frase completa.' for r in result['candidates'])
    bank.select(*args,quality=True,evaluate=evaluate)
    assert len(calls)==4


def test_content_retry_keeps_original_delivery_if_no_verified_quality_failure(tmp_path,monkeypatch):
    ref,calls,generate=setup_bank(tmp_path,monkeypatch)
    monkeypatch.setattr(bank,'verify',lambda *a:{'policy':bank.VERIFICATION_POLICY,'passed':len(calls)>3,'review_required':False})
    result=bank.select(tmp_path,'content',tmp_path/'out.wav','A complete phrase','en',ref,generate,lambda p:0.,quality=True,
        evaluate=lambda p:{'assessment':{'passed':True,'retry_recommended':False},'timing_passed':True})
    assert result['selected']==3 and not calls[-1].get('repair_delivery')
    assert result['candidates'][3]['file']=='take-03.wav'


def test_bounded_quality_failure_never_copies_bad_audio(tmp_path,monkeypatch):
    ref,calls,generate=setup_bank(tmp_path,monkeypatch)
    with pytest.raises(RuntimeError,match='automatic speech screening'):
        bank.select(tmp_path,'bad',tmp_path/'out.wav','Another phrase','en',ref,generate,lambda p:-100.,quality=True,
            evaluate=lambda p:{'assessment':{'passed':False,'retry_recommended':True},'timing_passed':True})
    assert len(calls)==settings.tts_quality_candidates+settings.tts_candidate_retry_budget
    assert not (tmp_path/'out.wav').exists()
    assert json.loads((tmp_path/'bad/selection.json').read_text())['status']=='failed_quality_gate'


def test_timing_fallback_survives_for_existing_translation_rewrite(tmp_path,monkeypatch):
    ref,calls,generate=setup_bank(tmp_path,monkeypatch)
    result=bank.select(tmp_path,'timing',tmp_path/'out.wav','A new sentence','en',ref,generate,lambda p:0.,quality=True,
        evaluate=lambda p:{'assessment':{'passed':True,'retry_recommended':False},'timing_passed':False})
    assert len(calls)==settings.tts_quality_candidates+settings.tts_candidate_retry_budget
    assert result['automatic_quality']['assessment']['passed']
    assert not result['automatic_quality']['timing_passed']


def test_quality_never_overrides_content_failure(tmp_path,monkeypatch):
    ref,calls,generate=setup_bank(tmp_path,monkeypatch)
    monkeypatch.setattr(bank,'verify',lambda *a:{'policy':bank.VERIFICATION_POLICY,'passed':False,'review_required':False,'qwen':{'text':''}})
    def forbidden(path):pytest.fail('Quality must not make incomplete content eligible')
    with pytest.raises(RuntimeError):
        bank.select(tmp_path,'missing',tmp_path/'out.wav','All words','en',ref,generate,lambda p:-100.,quality=True,evaluate=forbidden)


def test_cached_quality_evidence_revalidated_before_selection(tmp_path,monkeypatch):
    ref,calls,generate=setup_bank(tmp_path,monkeypatch)
    status={'passed':True}
    def evaluate(path):return {'assessment':{'passed':status['passed'],'retry_recommended':not status['passed']},'timing_passed':True}
    args=(tmp_path,'cache',tmp_path/'out.wav','Cache test','en',ref,generate,lambda p:0.)
    bank.select(*args,quality=True,evaluate=evaluate)
    status['passed']=False
    with pytest.raises(RuntimeError):bank.select(*args,quality=True,evaluate=evaluate)
    assert len(calls)==6  # cached initial waves, three new delivery repairs


def test_http_quality_cache_keys_wave_and_source_range(tmp_path,monkeypatch):
    from unittest.mock import MagicMock
    path=tmp_path/'audio.wav';wave(path)
    record=metric(audio_sha256=bank.sha256(path))
    response=MagicMock();response.__enter__.return_value.read.side_effect=lambda:json.dumps(record).encode()
    calls=[]
    def urlopen(request,**kw):calls.append(json.loads(request.data));return response
    monkeypatch.setattr(qc.urllib.request,'urlopen',urlopen)
    qc.measure(tmp_path/'cache',path,0.,2.);qc.measure(tmp_path/'cache',path,0.,2.)
    assert len(calls)==1 and set(calls[0])=={'audio_path','start_seconds','end_seconds'}
    record.update(start_seconds=.5,end_seconds=2.,seconds=1.5)
    qc.measure(tmp_path/'cache',path,.5,2.)
    assert len(calls)==2
    path.write_bytes(b'changed wave');record['audio_sha256']=bank.sha256(path)
    qc.measure(tmp_path/'cache',path,.5,2.)
    assert len(calls)==3
    record['devices']={'mos':'cpu'}
    with pytest.raises(RuntimeError,match='incompatible GPU'):qc.measure(tmp_path/'other',path,.5,2.)


@pytest.mark.parametrize('match_timing,fail_after_fit',[(True,False),(False,False),(True,True)])
def test_pipeline_checks_source_clock_and_fitted_wave(tmp_path,monkeypatch,match_timing,fail_after_fit):
    from app.pipeline import tts,tts_moss
    monkeypatch.setattr(settings,'tts_speech_qc_enabled',True)
    monkeypatch.setattr(settings,'tts_automatic_quality_enabled',True)
    monkeypatch.setattr(settings,'tts_activity_timing_enabled',True)
    monkeypatch.setattr(settings,'device','cpu')
    monkeypatch.setattr(tts,'_probe_duration',lambda p:1.)
    monkeypatch.setattr(tts,'take_score',lambda *a:0.)
    monkeypatch.setattr(tts,'_assemble_timeline',lambda *a:None)
    monkeypatch.setattr(tts,'_select_f5_reference',lambda ref,segs,work:(ref,'reference'))
    ref=tmp_path/'ref.wav';wave(ref);clocks=[];styles=[]
    def measure(root,path,start=0.,end=None):
        if path==ref:clocks.append((start,end));return metric()
        m=metric()
        if fail_after_fit and path.name.endswith('.kept.wav'):
            m['pitch'].update(median_hz=185,flat_pitch_seconds=.4)
        return m
    monkeypatch.setattr(qc,'measure',measure)
    monkeypatch.setattr(qc.duration_gate,'activity',lambda *a,**kw:{'intervals':[{'start':.1,'end':1.}],'seconds':1.})
    def synthesize(text,lang,reference,out,**kw):styles.append((text,kw));wave(out);return {}
    monkeypatch.setattr(tts_moss,'synthesize',synthesize)
    def select(root,key,out,text,lang,reference,generate,score,**kw):
        generate(text,out,19,index=3,repair_delivery=True)
        result=kw['evaluate'](out)
        assert result['assessment']['passed'] and result['timing_passed']
        return {'automatic_quality':result,'automatic_quality_retries':1,'selected':3}
    monkeypatch.setattr(bank,'select',select)
    monkeypatch.setattr(bank,'verify',lambda *a:{'passed':True,'review_required':False})
    row={'start':2.,'end':3.,'text':'Una frase nueva.','speaker':'new'}
    kwargs={'backend':'moss','source_duration_seconds':3.,'options':{
        'translation_profile':'quality','match_timing':match_timing,'source_offset_seconds':10.}}
    out=tmp_path/'out.wav'
    if fail_after_fit:
        with pytest.raises(tts.TTSError,match='fitted speech fails'):tts._synthesize_per_segment([row],[row],ref,'es',out,**kwargs)
        assert (tmp_path/'segments/segment-0.quality-review.json').is_file()
    else:
        tts._synthesize_per_segment([row],[row],ref,'es',out,**kwargs)
        result=json.loads(out.with_suffix('.timing.json').read_text())[0]
        assert result['automatic_quality']['assessment']['passed']
    assert clocks==[(12.,13.)]
    assert styles[0][0]=='Una frase nueva.' and styles[0][1]['style']=='conversational'
    assert styles[0][1]['target_seconds']==(1. if match_timing else None)


def test_timing_ready_candidate_beats_unready_rank(tmp_path,monkeypatch):
    ref,calls,generate=setup_bank(tmp_path,monkeypatch)
    def evaluate(path):return {'assessment':{'passed':True,'retry_recommended':False},'timing_passed':path.name=='take-02.wav'}
    report=bank.select(tmp_path,'ready',tmp_path/'out.wav','Complete sentence','en',ref,generate,
        lambda p:100. if p.name=='take-02.wav' else 0.,quality=True,evaluate=evaluate)
    assert report['selected']==2 and len(calls)==3


@pytest.mark.parametrize('timing_enabled',[True,False])
def test_final_export_rechecks_quality_after_aac_even_without_timing_gate(tmp_path,monkeypatch,timing_enabled):
    from app.pipeline import delivery_review
    source=metric();target=metric();target['pitch'].update(median_hz=185,flat_pitch_seconds=.4)
    source_activity=activity()
    row={'spoken_start':0.,'source_start':0.,'speech_seconds':2.,'text':'Whole sentence.',
        'source_activity':source_activity,'automatic_quality':{'source':source,'assessment':{'passed':True}}}
    if timing_enabled:row['timing_gate']={'passed':True}
    (tmp_path/'quality_report.json').write_text(json.dumps({'speech_timing':[row]}))
    (tmp_path/'translation.json').write_text(json.dumps({'target_language':'en'}))
    sf.write(tmp_path/'delivery_audio.wav',np.zeros(2*24000),24000)
    final=tmp_path/'final.mp4';final.write_bytes(b'delivered encode')
    monkeypatch.setattr(delivery_review.subprocess,'run',lambda *a,**kw:None)
    monkeypatch.setattr(delivery_review,'video_packets',lambda p:{'seconds':2,'fps':25,'frames':50})
    monkeypatch.setattr(bank,'verify',lambda *a:{'passed':True,'review_required':False,'whisper':{'matched':True}})
    monkeypatch.setattr(qc.duration_gate,'activity',lambda *a:source_activity)
    monkeypatch.setattr(qc,'measure',lambda *a:target)
    monkeypatch.setattr(settings,'delivery_gate_strict',True)
    with pytest.raises(RuntimeError,match='automatic speech screening failures'):delivery_review.review(tmp_path,final)
    result=json.loads((tmp_path/'delivery_review.json').read_text())
    assert result['content_failed_lines']==0 and result['automatic_quality_checked_lines']==1
    assert result['automatic_quality_failed_lines']==1
