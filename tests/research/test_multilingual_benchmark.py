"""Prevent mismatched source frames or identities from becoming comparisons."""
import copy
import importlib.util
from pathlib import Path
import pytest

ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('multilingual_benchmark',ROOT/'experiments/multilingual/benchmark.py')
m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)


def reports():
    rows=[]
    for lang in m.LANGUAGES:
        for speaker,case in [('S0','seamus-context-natural'),('S1','chris-technical-timed')]:
            start,end=m.MATCHED[speaker]; frames=end-start+10
            # Render crop smoothing differs with natural clip duration. The
            # measurement must use the same reference crop for every language.
            roi=[100 if lang=='es' else 120,0,480]
            rows.append({'case':f'{lang}-{case}','speaker':speaker,'language':lang,
                'source_start_frame':start,'frames':frames,'render':{'report':{
                    'frames':frames,'output_start_frame':0,'output_end_frame':frames,
                    'frame_rois':[roi]*frames}}})
    return rows


def test_complete_clips_and_paired_windows_use_shared_measurement_crops():
    rows=reports(); windows,refs=m.plan(rows)
    for row in rows:
        w=windows[row['case']]
        ref=next(r for r in refs if r['id']==row['speaker'])
        assert w[0]['rois']==ref['rois']
        assert w[0]['end_frame']==ref['end_frame']-ref['start_frame']
        assert sum(x['end_frame']-x['start_frame'] for x in w)==row['frames']
        assert w[0]['end_frame']==w[1]['start_frame']


@pytest.mark.parametrize('fault',['missing','duplicate','offset','identity','crop','renderer','incomplete_crops'])
def test_invalid_provenance_cannot_receive_matched_comparison(fault):
    rows=copy.deepcopy(reports())
    if fault=='missing': rows.pop()
    if fault=='duplicate': rows[-1]=copy.deepcopy(rows[0])
    if fault=='offset': rows[0]['source_start_frame']+=1
    if fault=='identity': rows[0]['speaker']='S1'
    if fault=='crop': rows[0]['render']['report']['frame_rois'][0]=[1800,0,480]
    if fault=='renderer': rows[0]['render']['report']['output_start_frame']=2
    if fault=='incomplete_crops': rows[0]['render']['report']['frame_rois'].pop()
    with pytest.raises(ValueError): m.plan(rows)


def test_changed_media_is_rejected_before_evaluation(tmp_path):
    media=tmp_path/'clip.mp4'; media.write_bytes(b'original media')
    sha=m.digest(media); m.verified(media,sha)
    media.write_bytes(b'changed media')
    with pytest.raises(ValueError,match='Checksum mismatch'): m.verified(media,sha)


def test_isolated_workers_select_each_dataset_once_without_recursive_spawning():
    from argparse import Namespace
    args=Namespace(references=True,languages='ja,hi',media=Path('/jobs/trials'),
        output=Path('/results'),cache=Path('/cache'),worker='2',
        baseline=Path('/jobs/baseline.mp4'),source_audio=Path('/jobs/input.mp4'),anchor_report=None)
    commands=m.isolated_commands(args,reports())
    names=[c[c.index('--dataset')+1] for c in commands]
    assert len(names)==len(set(names))==6
    assert names[:2]==['source','baseline']
    assert all(n.startswith(('ja-','hi-')) for n in names[2:])
    assert all('--isolated' not in c and '--references' in c for c in commands)


def test_incremental_language_batch_keeps_original_spanish_crops():
    original=[r for r in reports() if r['language'] in {'es','fr','de','pt','ja','zh','hi'}]
    korean=[r for r in reports() if r['language']=='ko']
    windows,refs=m.plan(korean,original,{'ko'})
    assert len(windows)==2 and all(r['rois'][0]==[100,0,480] for r in refs)
    with pytest.raises(ValueError,match='anchors'): m.plan(korean)
    with pytest.raises(ValueError,match='two distinct'): m.plan(korean,original,{'ko','gu'})
