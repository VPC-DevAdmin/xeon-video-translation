import json
import pytest
from app.options import JobOptions, enhancement_options
from app.pipeline import reference_bank,clause_timing,render_boundaries,render_review
from app import llm
from app.pipeline import duration_gate


def test_default_controls_are_a_noop():
    assert enhancement_options(JobOptions().model_dump())=={}
    assert enhancement_options({'quality_enhancements':{'color_mode':'stable_skin'}})=={'color_mode':'stable_skin'}


def test_experiments_require_quality_profile_at_request_validation():
    with pytest.raises(ValueError,match='quality translation profile'):
        JobOptions(quality_enhancements={'clause_timing':True})
    assert JobOptions(translation_profile='quality',quality_enhancements={'clause_timing':True}).quality_enhancements.clause_timing


@pytest.mark.parametrize('value',[{'phonemes':{'name':'<|prompt|>'}},{'speech_control':'unknown'},
                                 {'phonemes':{'Name':'neɪm','name':'neɪm'}},{'crop_mode':'reshape'},
                                 {'speech_control':'controlled','phonemes':{'[pause':'pɔːz'}}])
def test_invalid_experiment_controls_rejected(value):
    with pytest.raises(ValueError):JobOptions(quality_enhancements=value)


def segment(start,speaker,count=12):
    return {'start':start,'end':start+count*.5,'speaker':speaker,
        'words':[{'text':f'w{i}','start':start+i*.5,'end':start+i*.5+.4} for i in range(count)]}


def test_references_exclude_other_speaker_overlap():
    a=segment(0,'A',40); b=segment(2,'B',6)
    rows=reference_bank.candidates([a,b],'A')
    assert rows and all(r['start']>=b['end'] for r in rows)
    assert all(3<=r['end']-r['start']<=10 for r in rows)


def test_short_reference_is_not_filled_with_silence():
    assert reference_bank.candidates([segment(0,'A',4)],'A')==[]


def test_long_activity_spans_use_bounded_gpu_requests_and_stitch_offsets(monkeypatch):
    requests=[]
    def measure(root,path,start,end):
        requests.append((start,end))
        return {'intervals':[{'start':0.,'end':end-start}]}
    monkeypatch.setattr(duration_gate,'activity',measure)
    report=duration_gate.windowed_activity('cache','speech.wav',66.)
    assert all(b-a<=31 for a,b in requests)
    assert report['intervals']==[{'start':0.,'end':66.}]
    assert requests==[(0.,30.5),(29.5,60.5),(59.5,66.)]


def test_reference_score_rejects_clipping_and_rewards_clean_audio():
    quality={'estimated_mos':4.,'clipping_fraction':0.,'click_fraction':0.,'repetition':{'repeat_fraction':0.}}
    activity={'intervals':[{'start':0.,'end':4.}]}
    assert reference_bank.score(quality,activity)==4
    assert reference_bank.score({**quality,'clipping_fraction':.02},activity) is None
    assert reference_bank.score({**quality,'click_fraction':.001},activity)<4


def clauses():
    return [{'words':[{'text':'One.','start':0.,'end':1.},
                       {'text':'Two.','start':1.3,'end':2.}]}]


def test_bilingual_plan_preserves_all_target_words(tmp_path,monkeypatch):
    monkeypatch.setattr(llm,'configured',lambda:True)
    monkeypatch.setattr(llm,'chat',lambda *a,**k:json.dumps({'target_word_ends':[2,4]}))
    plan=clause_timing.plan(tmp_path,clauses(),0.,2.,'Uno aquí. Dos aquí.')
    assert [a['target_word_end'] for a in plan['anchors']]==[2,4]
    assert clause_timing.controls(plan['text'],plan)==[{'after_word':2,'seconds':.3}]
    result=clause_timing.assess(plan,[{'text':'Uno','end':.5},{'text':'aquí.','end':1.},
                                    {'text':'Dos','end':1.6},{'text':'aquí.','end':2.}])
    assert result['passed']
    assert not clause_timing.assess(plan,[{'text':'Uno','end':.5},{'text':'aquí.','end':1.9}])['passed']


@pytest.mark.parametrize('ends',[[2,2],[2,5],[0,4],[2.0,4],[],[4,2]])
def test_bad_or_reordered_clause_mapping_fails_closed(tmp_path,monkeypatch,ends):
    monkeypatch.setattr(llm,'configured',lambda:True)
    monkeypatch.setattr(llm,'chat',lambda *a,**k:json.dumps({'target_word_ends':ends}))
    result=clause_timing.plan(tmp_path,clauses(),0.,2.,'Uno aquí. Dos aquí.')
    assert result['anchors']==[] and result['review_required']
    assert result['reason']=='unreliable_bilingual_map'


def test_compound_name_alignment_does_not_count_words_blindly():
    plan={'text':'Vector Path aquí final','anchors':[{'target_word_end':2,'end':1.},{'target_word_end':4,'end':2.}]}
    assert clause_timing.assess(plan,[{'text':'VectorPath','end':1.},{'text':'aquí','end':1.5},{'text':'final','end':2.}])['passed']
    assert not clause_timing.assess(plan,[{'text':'Vector','end':1.},{'text':'aquí','end':1.5}])['passed']


def test_source_false_start_does_not_create_an_anchor_for_removed_words():
    rows=[{'words':[{'text':'And','start':0.,'end':.2},{'text':'a...','start':.2,'end':.5},
                    {'text':'a','start':.7,'end':.8},{'text':'model.','start':.8,'end':1.5}]}]
    assert len(clause_timing.source_clauses(rows,0.,1.5))==1


def test_clause_alignment_uses_target_language_number_normalization():
    plan={'text':'5 models are useful','anchors':[{'target_word_end':2,'end':1.},{'target_word_end':4,'end':2.}]}
    words=[{'text':'five','end':.3},{'text':'models','end':1.},{'text':'are','end':1.3},{'text':'useful','end':2.}]
    assert clause_timing.assess(plan,words,language='en')['passed']


def test_speech_boundaries_choose_silence_and_cuts_without_missing_frames():
    activity={'intervals':[{'start':0.,'end':7.7},{'start':8.1,'end':19.8}]}
    windows=render_boundaries.plan(0.,20.,8.,.4,activity,[300])
    assert windows[0][1]==7.92
    assert any(w[1]==12 for w in windows)
    assert all(round((w[3]-w[2])*25)<=450 for w in windows)
    assert all(a[1]==b[0] for a,b in zip(windows,windows[1:]))
    assert all(not (w[2]<12<w[3]) for w in windows)


@pytest.mark.parametrize('frames',range(1,700,17))
def test_window_plan_covers_exact_source_timeline(frames):
    windows=render_boundaries.plan(.2,.2+frames/25,8.,.4,{'intervals':[]})
    assert round(sum(w[1]-w[0] for w in windows)*25)==frames
    assert all(a[1]==b[0] for a,b in zip(windows,windows[1:]))


def audit(offset=0,distance=5.,flow=.01,confidence=4.,motion=1.):
    return {'temporal_diagnostics':{'review_frames':[]},'learned_diagnostics':{
        'policy':'cuda-video-qc-v1','cpu_offload':False,'flow_excess_mean':flow,
        'sync':{'offset_frames':offset,'min_distance':distance,'confidence':confidence,'mouth_motion':motion,'reliable':True}}}


def test_learned_selection_rejects_frozen_mouth_bad_offset_or_flicker():
    base=audit(offset=2)
    assert render_review.learned_better(base,audit(offset=0))
    assert not render_review.learned_better(base,audit(offset=0,motion=0.))
    assert not render_review.learned_better(base,audit(offset=3,distance=3.))
    assert not render_review.learned_better(base,audit(offset=0,flow=.03))
    assert not render_review.learned_better(base,audit(offset=0,confidence=1.))
    assert not render_review.learned_better(base,audit(offset=0,distance=float('nan')))
    jumping=audit(offset=0)
    jumping['temporal_diagnostics']['review_frames']=[1]
    assert not render_review.learned_better(base,jumping)
