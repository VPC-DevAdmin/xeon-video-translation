import json
from types import SimpleNamespace
import numpy as np
import pytest
import soundfile as sf
from app.config import settings
from app.options import JobOptions
from app.pipeline import speech_candidates as bank, tts, render_review, delivery_review


def wave(path, quiet_tail=True):
    data = np.sin(np.arange(24000)*.03).astype('float32')*.1
    if quiet_tail: data[-2400:] *= .001
    sf.write(path, data, 24000, subtype='PCM_24')


def test_pronunciations_keep_boundaries_and_do_not_cascade():
    text='VectorPath; VectorPathway; VECTORPATH. Chris Branch.'
    result=bank.spoken_text(text, {'VectorPath':'Vector Path','Vector':'new','Chris':'Chris Branch'})
    assert result=='Vector Path; VectorPathway; Vector Path. Chris Branch Branch.'
    assert text.startswith('VectorPath;')


def test_invalid_and_case_ambiguous_profiles_fail():
    with pytest.raises(ValueError):JobOptions(pronunciations={'Chris':'Chris','CHRIS':'different'})
    with pytest.raises(ValueError):JobOptions(pronunciations={'Chris':''})


def test_content_failure_beats_perfect_timing_or_voice_score():
    rows=[{'candidate':0,'score':-100,'verification':{'passed':False}},
          {'candidate':1,'score':20,'verification':{'passed':True}},
          {'candidate':2,'score':None,'verification':{'passed':True}}]
    assert bank.choose(rows)['candidate']==1


def test_ambiguous_content_never_eligible():
    with pytest.raises(RuntimeError,match='No complete'):
        bank.choose([{'candidate':0,'score':0,'verification':{'passed':None}}])


def test_zero_edge_trim_keeps_quiet_last_phoneme(tmp_path):
    path=tmp_path/'take.wav';wave(path)
    before,rate=sf.read(path)
    bank.trim_zero_edges(path)
    after,_=sf.read(path)
    assert len(after)==len(before) and np.array_equal(before,after)


def test_three_candidates_cache_seed_and_regenerate_corruption(tmp_path,monkeypatch):
    calls=[]
    ref=tmp_path/'ref.wav';wave(ref)
    out=tmp_path/'out.wav'
    monkeypatch.setattr(bank,'verify',lambda *a:{'policy':bank.VERIFICATION_POLICY,'passed':True,'review_required':False})
    def generate(text,path,seed,**kwargs):calls.append(seed);wave(path);return {'seed':seed}
    args=(tmp_path/'bank','key',out,'Soy Maria.','es',ref,generate,lambda path:1.)
    report=bank.select(*args,quality=True)
    assert len(calls)==3 and report['selected']==0
    first=calls[:]
    bank.select(*args,quality=True)
    assert calls==first
    (tmp_path/'bank/key/take-01.wav').write_bytes(b'corrupt')
    bank.select(*args,quality=True)
    assert calls==first+[first[1]]
    assert json.loads((tmp_path/'bank/key/selection.json').read_text())['reference_sha256']==bank.sha256(ref)


def test_initial_takes_made_at_once_give_the_same_takes_and_choice(tmp_path,monkeypatch):
    import threading, time
    from app.pipeline import tts_moss
    ref=tmp_path/'ref.wav';wave(ref)
    busy=[];peak=[];guard=threading.Lock()
    # Only take 2 passes its content check.
    monkeypatch.setattr(bank,'verify',lambda path,*a:{'policy':bank.VERIFICATION_POLICY,
        'passed':'take-02' in str(path),
        'review_required':False})
    def run(name,parallel):
        calls=[]
        def generate(text,path,seed,**kwargs):
            with guard:busy.append(1);peak.append(len(busy))
            time.sleep(.05);wave(path)
            with guard:busy.pop();calls.append((kwargs['index'],seed))
            return {'seed':seed}
        scores={'take-00':3.,'take-01':1.,'take-02':2.}
        report=bank.select(tmp_path/name,'key',tmp_path/f'{name}.wav','Soy Maria.','es',ref,generate,
            lambda path:scores[path.stem],quality=True,parallel=parallel)
        return report,calls
    peak.clear();one,calls_one=run('one',1);assert max(peak)==1
    peak.clear();three,calls_three=run('three',3);assert max(peak)==3
    assert sorted(calls_one)==sorted(calls_three) and [c[0] for c in calls_one]==[0,1,2]
    strip=lambda r:[(c['candidate'],c['seed'],c['file'],c['score'],c['verification']['passed']) for c in r['candidates']]
    assert strip(one)==strip(three) and one['selected']==three['selected']==2
    # A second run reads the saved takes; nothing is generated again.
    again,calls=run('three',3);assert calls==[] and again['selected']==2
    # Extra attempts start together but are taken up in order: the first that
    # passes ends the line, and those after it are never candidates.
    monkeypatch.setattr(bank,'verify',lambda path,*a:{'policy':bank.VERIFICATION_POLICY,
        'passed':path.stem in {'take-04','take-05'},'review_required':False})
    def retry(name,parallel):
        calls=[]
        def generate(text,path,seed,**kwargs):
            time.sleep(.05 if kwargs['index']!=4 else .01);wave(path);calls.append((kwargs['index'],seed));return {'seed':seed}
        report=bank.select(tmp_path/name,'key',tmp_path/f'{name}.wav','Soy Maria.','es',ref,generate,
            lambda path:1.,quality=True,parallel=parallel)
        return report,calls
    slow,calls_slow=retry('slow',1);fast,calls_fast=retry('fast',3)
    assert [c[0] for c in calls_slow]==[0,1,2,3,4] and strip(slow)==strip(fast) and fast['selected']==4
    assert [c['candidate'] for c in fast['candidates']]==[0,1,2,3,4]
    assert dict(calls_slow)==dict(c for c in calls_fast if c[0]<5)
    time.sleep(.3);assert not (tmp_path/'fast/key/take-05.wav').exists() and (tmp_path/'fast/key/take-04.wav').exists()
    # One request per replica at a time, whatever the number of callers.
    monkeypatch.setattr(settings,'tts_moss_urls','http://a:8000, http://b:8000')
    assert tts_moss.urls()==['http://a:8000','http://b:8000']
    held=[]
    with tts_moss._replica() as first, tts_moss._replica() as second:
        held=[first,second]
        waiter=threading.Thread(target=lambda:tts_moss._replica().__enter__(),daemon=True);waiter.start()
        waiter.join(.1);assert waiter.is_alive()
    waiter.join(1);assert not waiter.is_alive() and sorted(held)==tts_moss.urls()
    monkeypatch.setattr(settings,'tts_moss_urls','');assert tts_moss.urls()==[settings.tts_moss_url.rstrip('/')]


def test_fast_retries_only_failed_content_and_has_hard_budget(tmp_path,monkeypatch):
    ref=tmp_path/'ref.wav';wave(ref)
    generated=[]
    def generate(text,path,seed,**kwargs):generated.append(seed);wave(path);return {}
    monkeypatch.setattr(bank,'verify',lambda *a:{'policy':bank.VERIFICATION_POLICY,'passed':len(generated)>=2,'review_required':False})
    report=bank.select(tmp_path,'retry',tmp_path/'out.wav','Palabras','es',ref,generate,lambda p:0,quality=False)
    assert len(generated)==2 and report['selected']==1
    monkeypatch.setattr(bank,'verify',lambda *a:{'policy':bank.VERIFICATION_POLICY,'passed':False,'review_required':False,'qwen':{'text':''}})
    generated.clear()
    with pytest.raises(RuntimeError,match='No complete'):
        bank.select(tmp_path,'failure',tmp_path/'out.wav','Palabras','es',ref,generate,lambda p:0,quality=False)
    assert len(generated)==1+settings.tts_candidate_retry_budget


def test_verifier_outage_never_creates_success(tmp_path,monkeypatch):
    ref=tmp_path/'ref.wav';wave(ref)
    def unavailable(*a):raise OSError('offline')
    monkeypatch.setattr(bank,'verify',unavailable)
    with pytest.raises(OSError,match='offline'):
        bank.select(tmp_path,'offline',tmp_path/'out.wav','Palabras','es',ref,lambda t,p,s,**kw:wave(p),lambda p:0,quality=False)
    assert not (tmp_path/'out.wav').exists()


def test_independent_recognition_never_receives_expected_text(tmp_path,monkeypatch):
    path=tmp_path/'take.wav';wave(path)
    monkeypatch.setattr(bank,'recognize',lambda p,l:{'text':'Soy Maria.'})
    calls=[]
    def transcribe(path,**kw):
        calls.append(kw)
        return iter([SimpleNamespace(text='Soy Maria.',words=[SimpleNamespace(word='Soy',start=0.,end=.2,probability=.95),SimpleNamespace(word='Maria',start=.2,end=.8,probability=.95)])]),None
    from app.pipeline import transcribe as module
    monkeypatch.setattr(module,'_get_model',lambda:SimpleNamespace(transcribe=transcribe))
    assert bank.verify(path,'es','Soy Maria.')['passed']
    assert not any(k in calls[0] for k in ('initial_prompt','prefix','hotwords'))
    assert not bank.verify(path,'es','Soy Maria de la empresa.')['passed']


def audit(flags,**updates):
    value={'roi':[10,10,30],'face_identity':0,'frames':4,'output_start_frame':0,'output_end_frame':4,
           'checkpoint_sha256':'pinned','audit_available':True,'temporal_diagnostics':{'review_frames':list(range(flags))},
           'appearance_diagnostics':{'chin_texture_review_frames':[],'upper_face_review_frames':[]}}
    value.update(updates);return value


def test_video_retry_preserves_timeline_and_does_not_accept_texture_loss(tmp_path):
    output=tmp_path/'render.mp4';calls=[]
    def run(backend,source,audio,path,**kw):
        calls.append(kw['quality_overrides']['seed']);path.write_bytes(bytes([len(calls)]))
        report=audit(4 if len(calls)==1 else 0)
        if len(calls)==2:report['appearance_diagnostics']['chin_texture_review_frames']=[0]
        path.with_suffix('.quality.json').write_text(json.dumps(report))
    result=render_review.render(run,'tbdub',None,None,output,{'seed':42},quality=True)
    assert calls==[42,1051] and output.read_bytes()==b'\1'
    assert result['automatic_retake']['review_required']
    assert not render_review.compatible(audit(3),audit(0,face_identity=1))


def test_retake_rendered_alongside_gives_the_same_choice_and_falls_back_when_no_replica_is_free(tmp_path):
    from contextlib import contextmanager
    import threading
    def run_with(flags_by_seed,seen):
        def run(backend,source,audio,path,**kw):
            seed=kw['quality_overrides']['seed'];seen.append((seed,threading.current_thread().name))
            path.write_bytes(str(seed).encode())
            path.with_name(path.stem+'.trail.mp4').write_bytes(b'trail-%d'%seed)
            path.with_suffix('.quality.json').write_text(json.dumps(audit(flags_by_seed[seed])))
        return run
    @contextmanager
    def free(): yield 'http://spare'
    @contextmanager
    def busy(): yield None
    # Retake is better: chosen, exactly as when rendered afterwards, and it ran on its own thread.
    seen=[];output=tmp_path/'a.mp4'
    result=render_review.render(run_with({42:5,1051:1},seen),'tbdub',None,None,output,{'seed':42},quality=True,spare=free)
    assert sorted(s for s,_ in seen)==[42,1051] and output.read_bytes()==b'1051'
    assert output.with_name('a.trail.mp4').read_bytes()==b'trail-1051'
    assert any(n.startswith('tbdub-retake') for s,n in seen if s==1051)
    assert result['automatic_retake']['rendered_alongside'] and [a['selected'] for a in result['automatic_retake']['attempts']]==[False,True]
    # First take needs no retake: the early one is discarded, as if it had never been rendered.
    seen=[];output=tmp_path/'b.mp4'
    result=render_review.render(run_with({42:1,1051:0},seen),'tbdub',None,None,output,{'seed':42},quality=True,spare=free)
    assert output.read_bytes()==b'42' and not (tmp_path/'b.retry-0.mp4').exists() and not (tmp_path/'b.retry-0.quality.json').exists()
    assert len(result['automatic_retake']['attempts'])==1
    # No free replica: the retake runs afterwards on the caller's own lease.
    seen=[];output=tmp_path/'c.mp4'
    render_review.render(run_with({42:5,1051:1},seen),'tbdub',None,None,output,{'seed':42},quality=True,spare=busy)
    assert [s for s,_ in seen]==[42,1051] and output.read_bytes()==b'1051'


def test_moss_bank_integrates_display_and_spoken_text_and_post_fit_check(tmp_path,monkeypatch):
    monkeypatch.setattr(settings,'tts_speech_qc_enabled',True)
    monkeypatch.setattr(settings,'device','cpu')
    monkeypatch.setattr(tts,'_probe_duration',lambda p:1.)
    monkeypatch.setattr(tts,'_assemble_timeline',lambda *a:None)
    def pick(ref,segments,work):return ref,'speaker reference'
    monkeypatch.setattr(tts,'_select_f5_reference',pick)
    seen=[]
    def select(root,key,path,text,*args,**kwargs):
        seen.append(text);wave(path);return {'policy':bank.POLICY,'seed':1,'selected':0}
    monkeypatch.setattr(bank,'select',select)
    checks=[]
    monkeypatch.setattr(bank,'verify',lambda p,l,t:checks.append(t) or {'policy':bank.VERIFICATION_POLICY,'passed':True,'review_required':False})
    def forbidden(*a):pytest.fail('Timestamp/energy trimming cannot alter a verified continuous take')
    monkeypatch.setattr(tts,'_trim_tail_via_whisper',forbidden)
    monkeypatch.setattr(tts,'_trim_to_speech',forbidden)
    ref=tmp_path/'ref.wav';wave(ref)
    segment={'start':0.,'end':2.,'text':'Soy Maria de VectorPath.','speaker':'unseen'}
    tts._synthesize_per_segment([segment],[segment],ref,'es',tmp_path/'out.wav',backend='moss',
        options={'translation_profile':'quality','pronunciations':{'VectorPath':'Vector Path'}})
    assert seen==checks==['Soy Maria de Vector Path.']
    row=json.loads((tmp_path/'out.timing.json').read_text())[0]
    assert row['text']=='Soy Maria de VectorPath.' and row['spoken_text']=='Soy Maria de Vector Path.'


def test_missing_and_duplicate_video_pts_fail(monkeypatch):
    monkeypatch.setattr(delivery_review.subprocess,'check_output',lambda *a,**kw:json.dumps({'streams':[{'avg_frame_rate':'25/1'}],'packets':[{'pts_time':'0'},{'pts_time':'.08'}]}).encode())
    with pytest.raises(RuntimeError,match='timestamps'):delivery_review.video_packets('unused')


def test_timing_uses_only_existing_span_padding_without_trimming_a_take(tmp_path,monkeypatch):
    monkeypatch.setattr(settings,'tts_speech_qc_enabled',True)
    monkeypatch.setattr(settings,'device','cpu')
    monkeypatch.setattr(tts,'_probe_duration',lambda p:1.9614 if p.name.endswith('.kept.wav') else 2.48)
    monkeypatch.setattr(tts,'_assemble_timeline',lambda *a:None)
    monkeypatch.setattr(tts,'_select_f5_reference',lambda ref,segs,work:(ref,'reference text'))
    monkeypatch.setattr(tts,'take_score',lambda *a:0.)
    monkeypatch.setattr(tts,'_maybe_time_stretch',lambda p,target_duration,max_speed:None)
    def select(root,key,path,*args,**kw):wave(path);return {'policy':bank.POLICY}
    monkeypatch.setattr(bank,'select',select)
    monkeypatch.setattr(bank,'verify',lambda *a:{'policy':bank.VERIFICATION_POLICY,'passed':True,'review_required':False})
    ref=tmp_path/'ref.wav';wave(ref)
    row={'start':.12,'end':1.90,'text':'Soy otra persona.','speaker':'new'}
    tts._synthesize_per_segment([row],[row],ref,'es',tmp_path/'out.wav',backend='moss',source_duration_seconds=1.96,
        options={'translation_profile':'quality'})
    timing=json.loads((tmp_path/'out.timing.json').read_text())[0]
    assert timing['start']==.12 and timing['placed_start']==0. and timing['onset_advance_seconds']==.12
    assert row['start']==.12 and row['spoken_start']==0.


def test_spelling_equivalence_never_drops_negation_or_names():
    assert bank.normalized('Ok, okey, okay.','es') == bank.normalized('okay okay okay','es')
    assert bank.normalized('Soy Chris Branch de VectorPath','es') != bank.normalized('Soy Chris de VectorPath','es')
    assert bank.normalized('No entiendo cómo funciona ni se ejecuta','es') != bank.normalized('Entiendo cómo funciona y se ejecuta','es')


def test_automatic_quality_voice_requires_gpu_overlay_and_respects_overrides(monkeypatch):
    from app.options import quality_voice
    options={'translation_profile':'quality'}
    monkeypatch.setattr(settings,'tts_speech_qc_enabled',False)
    assert quality_voice('auto','es',options)=='auto'
    monkeypatch.setattr(settings,'tts_speech_qc_enabled',True)
    assert quality_voice('auto','es',options)=='moss'
    assert quality_voice('auto','en',options)=='moss'
    assert quality_voice('xtts','es',options)=='xtts'
    assert quality_voice('auto','fr',options)=='moss'
    assert quality_voice('auto','xx',options)=='auto'
    assert quality_voice('auto','es',{'translation_profile':'fast'})=='auto'
    assert quality_voice('auto','es',{**options,'voice':'Voice A'})=='auto'


def test_delivery_context_keeps_real_gaps_without_neighbour_words():
    rows=[{'spoken_start':0,'speech_seconds':1}, {'spoken_start':1.06,'speech_seconds':2},
          {'spoken_start':3.1,'speech_seconds':1}]
    assert delivery_review.recognition_window(rows,0,4.1)==(0,1.06)
    assert delivery_review.recognition_window(rows,1,4.1)==(1,3.1)
    assert delivery_review.recognition_window(rows,2,4.1)==(3.06,4.1)


def test_delivery_context_does_not_expand_overlapping_speech():
    rows=[{'spoken_start':0,'speech_seconds':1.1}, {'spoken_start':1,'speech_seconds':2}]
    assert delivery_review.recognition_window(rows,1,3)==(1,3)


@pytest.mark.parametrize('context_passed,whisper_matched,accepted',[(True,True,True),(True,False,False),(False,True,False)])
def test_delivery_context_retry_requires_both_recognizers_and_keeps_failure(tmp_path,monkeypatch,context_passed,whisper_matched,accepted):
    import soundfile as sf
    import numpy as np
    monkeypatch.setattr(delivery_review.subprocess,'run',lambda *a,**kw:None)
    monkeypatch.setattr(delivery_review,'video_packets',lambda p:{'seconds':4,'frames':100,'fps':25})
    rows=[{'spoken_start':1.,'speech_seconds':1.,'text':'Complete sentence.'}]
    (tmp_path/'quality_report.json').write_text(json.dumps({'speech_timing':rows}))
    (tmp_path/'translation.json').write_text(json.dumps({'target_language':'en'}))
    sf.write(tmp_path/'delivery_audio.wav',np.zeros(4*24000),24000)
    final=tmp_path/'final.mp4';final.write_bytes(b'encoded final stays unchanged')
    results=iter([
        {'passed':False,'review_required':False,'whisper':{'matched':True},'reason':'content_mismatch','qwen':{'text':''}},
        {'passed':context_passed,'review_required':False,'whisper':{'matched':whisper_matched},'reason':'complete_match'}])
    monkeypatch.setattr(bank,'verify',lambda *a:next(results))
    if accepted:
        result=delivery_review.review(tmp_path,final)
        assert result['review_required_lines']==1 and result['content_failed_lines']==0
    else:
        with pytest.raises(RuntimeError,match='unverified'):delivery_review.review(tmp_path,final)
    report=json.loads((tmp_path/'delivery_review.json').read_text())
    attempts=report['lines'][0]['recognition_attempts']
    assert len(attempts)==2 and not attempts[0]['verification']['passed']
    assert (attempts[1]['start'],attempts[1]['end'])==(.9,2.1)
    assert final.read_bytes()==b'encoded final stays unchanged'


def test_takes_made_in_one_pass_are_judged_in_the_same_order_and_unneeded_ones_leave_no_trace(tmp_path,monkeypatch):
    import threading,time
    ref=tmp_path/'ref.wav';wave(ref)
    def run(name,passing,many,wait=0.):
        monkeypatch.setattr(bank,'verify',lambda path,*a:{'policy':bank.VERIFICATION_POLICY,
            'passed':path.stem in passing,'review_required':False})
        passes=[];singles=[]
        def generate(text,path,seed,**kwargs):
            wave(path);singles.append(kwargs['index']);return {'seed':seed}
        def generate_many(text,takes,*,repair_delivery=False,ahead=None):
            if ahead is not None:
                # Made ahead: withdrawn if its turn never comes while it waits.
                deadline=time.time()+wait
                while time.time()<deadline and not ahead.needed.is_set():
                    if ahead.dropped.is_set():return None
                    time.sleep(.01)
            passes.append([index for index,_,_ in takes])
            for _,path,_ in takes:wave(path)
            return [{'seed':seed} for _,_,seed in takes]
        report=bank.select(tmp_path/name,'key',tmp_path/f'{name}.wav','Soy Maria.','es',ref,generate,
            lambda path:1.,quality=True,parallel=3,generate_many=generate_many if many else None)
        return report,passes,singles
    strip=lambda r:[(c['candidate'],c['seed'],c['file'],c['score'],c['verification']['passed']) for c in r['candidates']]
    # An initial take passes: the extra attempts started ahead are withdrawn.
    alone,_,singles=run('alone',{'take-01'},False)
    together,passes,none=run('together',{'take-01'},True,wait=5)
    assert strip(alone)==strip(together) and alone['selected']==together['selected']==1
    assert passes==[[0,1,2]] and none==[] and sorted(singles)==[0,1,2]
    assert not list((tmp_path/'together/key').glob('take-03*'))
    # ...or were already made: they are removed and were never candidates.
    made,passes,_=run('made',{'take-01'},True)
    time.sleep(.3)
    assert sorted(passes)==[[0,1,2],[3,4,5]] and [c['candidate'] for c in made['candidates']]==[0,1,2]
    assert not list((tmp_path/'made/key').glob('take-0[345]*'))
    # No initial take passes: the attempts made ahead are taken up in order.
    slow,_,_=run('slow',{'take-04','take-05'},False)
    fast,passes,none=run('fast',{'take-04','take-05'},True,wait=5)
    assert strip(slow)==strip(fast) and fast['selected']==4 and sorted(passes)==[[0,1,2],[3,4,5]] and none==[]
    time.sleep(.3);assert not (tmp_path/'fast/key/take-05.wav').exists() and (tmp_path/'fast/key/take-04.wav').exists()
    # Saved takes are read back: none that was judged is made again (the attempt
    # the order never reached may be started once more, and is dropped again).
    again,passes,none=run('fast',{'take-04','take-05'},True)
    assert all(made==[5] for made in passes) and none==[] and again['selected']==4 and strip(again)==strip(fast)


def test_requests_made_ahead_yield_replicas_to_needed_ones(monkeypatch):
    import threading,time
    from app.pipeline import tts_moss
    pool=tts_moss._Replicas(['a'])
    order=[];held=pool.take(None)
    ahead=tts_moss.Ahead();ahead.since-=2  # past its first second
    def want(name,request):
        url=pool.take(request);order.append(name);time.sleep(.02);pool.give(url)
    first=threading.Thread(target=want,args=('ahead',ahead));first.start();time.sleep(.05)
    second=threading.Thread(target=want,args=('needed',None));second.start();time.sleep(.05)
    pool.give(held);first.join();second.join()
    assert order==['needed','ahead']
    # Withdrawn while waiting: it never takes a replica.
    held=pool.take(None);gone=tts_moss.Ahead();gone.since-=2;seen=[]
    def withdrawn():
        try:pool.take(gone)
        except tts_moss.Withdrawn:seen.append(True)
    waiter=threading.Thread(target=withdrawn);waiter.start();time.sleep(.05);gone.dropped.set();waiter.join(2)
    assert seen==[True] and pool.free==[];pool.give(held)
    # Once needed it is an ordinary request, served in arrival order.
    held=pool.take(None);order.clear();promoted=tts_moss.Ahead();promoted.since-=2
    first=threading.Thread(target=want,args=('promoted',promoted));first.start();time.sleep(.05)
    second=threading.Thread(target=want,args=('later',None));second.start();time.sleep(.05)
    promoted.needed.set();time.sleep(.1);pool.give(held);first.join();second.join()
    assert order==['promoted','later']
