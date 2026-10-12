import importlib.util
import json
from pathlib import Path
import pytest

ROOT=Path(__file__).resolve().parents[2]


def module(name):
    spec=importlib.util.spec_from_file_location('studio_'+name,ROOT/'experiments/longcat_studio'/f'{name}.py')
    loaded=importlib.util.module_from_spec(spec);spec.loader.exec_module(loaded);return loaded


def test_style_uses_speaker_segments_and_measured_time():
    prepare=module('prepare')
    source={'segments':[dict(speaker='S0',start=0,end=3,text='Chris, what is a model?'),
                        dict(speaker='S1',start=4,end=8,text='Yeah, great question. A model is numbers, right?')]}
    evidence=prepare.analyze_style(source)
    assert evidence['speakers']['S0']['questions']==1
    assert evidence['speakers']['S1']['phrase_counts']['great question']==1
    assert evidence['speakers']['S1']['speaking_seconds']==4
    assert 'One two-minute recording' in evidence['limitations'][0]


def test_native_timeline_rejects_truncation_or_overlapping_speakers():
    prepare=module('prepare')
    turns=[dict(id='a',speaker='S0',text='Question?'),dict(id='b',speaker='S1',text='Answer.')]
    result=prepare.timeline(turns,[5,11])
    assert result[0]['start']==.24 and result[1]['start']>result[0]['end']
    with pytest.raises(ValueError):prepare.timeline(turns,[16,14])
    with pytest.raises(ValueError):prepare.timeline(turns,[5,0])


def test_diagram_fades_follow_recognized_narration_without_overlap():
    board=module('lightboard')
    timeline=dict(turns=[dict(id='chris-explanation',start=5,end=17),dict(id='chris-summary',start=20,end=29)],
        words=[dict(text='GPU',speaker='S1',start=7.4,end=7.8),dict(text='tools,',speaker='S1',start=12,end=12.4)])
    cues=board.cues(timeline)
    assert cues[0]['anchor_seconds']==7.4 and cues[1]['anchor_seconds']==12
    assert cues[0]['last']<cues[1]['first'] and cues[1]['last']<cues[2]['first']
    for cue in cues:
        assert board.opacity(cue['first'],cue['first'],cue['last'])==0
        assert board.opacity(cue['last'],cue['first'],cue['last'])==0
        assert board.opacity((cue['first']+cue['last'])/2,cue['first'],cue['last'])==1


def test_trial_preserves_original_references_and_unquantized_models():
    plan=json.loads((ROOT/'experiments/longcat_studio/conversation.json').read_text())
    approved=json.loads((ROOT/'experiments/multilingual/cases.json').read_text())
    assert plan['references']==approved['references']
    assert plan['duration_seconds']==30 and plan['fps']==25
    assert [t['speaker'] for t in plan['turns']]==['S0','S1','S0','S1']
    assert plan['models']['quantization'] is False
    assert 'balance shifts with the workload' in plan['turns'][-1]['text']
    assert plan['models']['sampling_steps']==8


def test_cuda_continuation_guard_precedes_tensor_batch_conversion():
    patch=(ROOT/'experiments/longcat_studio/native-tensors.patch').read_text()
    assert "+    if isinstance(video, torch.Tensor) and video.device.type == 'cuda':" in patch
    assert ' if isinstance(video, list) and isinstance(video[0], np.ndarray)' in patch
    assert 'both_cuda' in patch


def test_global_alignment_rejects_incomplete_inconsistent_or_weak_measurements():
    align=module('alignment')
    timeline={'turns':[{'id':s} for s in ('q','a','check','summary')]}
    rows=[dict(turn=t['id'],crop_margin=m,available=True,confidence=6.,offset_frames=-2)
          for t in timeline['turns'] for m in (.9,1.)]
    assert align.choose_offset(dict(frames=750,fps=25,syncnet=rows),timeline)[0]==-2
    assert align.choose_offset(dict(frames=253,fps=25,syncnet=rows),timeline)[0]==0
    changed=[dict(r) for r in rows];changed[-1]['offset_frames']=1
    assert align.choose_offset(dict(frames=750,fps=25,syncnet=changed),timeline)[0]==0
    changed=[dict(r) for r in rows];changed[-1]['confidence']=1.
    assert align.choose_offset(dict(frames=750,fps=25,syncnet=changed),timeline)[0]==0
