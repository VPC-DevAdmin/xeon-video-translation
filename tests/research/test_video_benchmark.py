"""Benchmark coverage, missing-data and exact export-grid contracts."""
import importlib.util
from pathlib import Path
import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[2]/'experiments/video_benchmark'
spec=importlib.util.spec_from_file_location('video_benchmark_metrics',ROOT/'metrics.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


def report(start=0,end=4,tracked=None):
    audit={'output_start_frame':2,'output_end_frame':6,'frames':4,'roi':[0,0,100]}
    if tracked is not None:audit['frame_rois']=tracked
    return {'windows':[{'start':start/25,'end':end/25,'audit':audit}]}


def test_exported_tracked_crops_exclude_context():
    rois=[[i,0,100] for i in range(6)]
    w=m.windows_for(report(tracked=rois),4,200,200)[0]
    assert w['rois']==rois[2:6]
    assert w['start_frame']==0 and w['end_frame']==4


@pytest.mark.parametrize('change',['context','bounds','overlap','missing'])
def test_invalid_frame_grid_cannot_receive_scores(change):
    p=report()
    if change=='context':p['windows'][0]['audit']['output_end_frame']=7
    if change=='bounds':p['windows'][0]['audit']['roi']=[150,0,100]
    if change=='overlap':p['windows'].append(p['windows'][0])
    if change=='missing':p['windows'][0]['audit']['frame_rois']=[[0,0,100]]*5
    with pytest.raises(ValueError):m.windows_for(p,4,200,200)


def test_missed_faces_are_unassessed_not_perfect():
    p=np.full((10,478,3),np.nan)
    metrics=m.landmark_metrics(p,np.zeros(10,dtype=bool),np.zeros(10))
    for observation in metrics.values():
        assert observation['value'] is None
        assert observation['status']=='unassessed'
        assert observation['assessed_frames']==0
    assert m.head_metric(np.full((10,5),np.nan))['value'] is None


def test_silence_gate_excludes_brief_pauses_and_counts_no_eligible_frames():
    speech=np.array([1]*2+[0]*7+[1]*2+[0]*8,dtype=bool)
    silent=m.retained_silence(speech,25)
    assert not silent[:11].any() and silent[11:].all()
    p=np.ones((10,478,3))*.5
    p[:,33,0]=.3;p[:,263,0]=.7;p[:,133,0]=.3;p[:,362,0]=.7
    result=m.landmark_metrics(p,np.ones(10,dtype=bool),np.arange(10))
    assert result['silent_lip_stability']['eligible_frames']==0
    assert result['silent_lip_stability']['coverage'] is None
    assert result['silent_lip_stability']['value'] is None
    assert result['lip_sync']['value'] is None  # constant mouth, normalization has no range


def test_no_expression_or_pose_transition_across_missing_frames():
    p=np.ones((3,478,3))*.5
    p[:,m.LEFT_EYE,0]=.3;p[:,m.RIGHT_EYE,0]=.7
    p[1]=np.nan;p[2,m.LEFT_BROW,1]=.9
    r=m.landmark_metrics(p,np.ones(3,dtype=bool),np.arange(3))
    assert r['eyebrow_dynamics']['value'] is None
    assert r['eyebrow_dynamics']['assessed_frames']==0
    poses=np.array([[0,0,0,100,100],[np.nan]*5,[100,0,0,100,100]])
    assert m.head_metric(poses)['value'] is None


def test_head_formula_matches_theval_with_full_coverage():
    p=np.array([[0,10,5,100,100],[2,12,6,101,103],[6,11,7,104,102]],dtype=float)
    avg_std=np.std(p[:,:3],axis=0).mean()
    avg_deriv_var=np.var(np.diff(p[:,:3],axis=0),axis=0).mean()
    avg_trans_var=np.var(p[:,3:],axis=0).mean()
    assert m.head_metric(p)['value']==pytest.approx(np.sqrt(avg_std*avg_deriv_var+avg_trans_var))


def test_aggregate_retains_missing_coverage_and_nonfinite_scores():
    bad=m.distribution([np.nan,None],2)
    good=m.distribution([20,40],2)
    rows=[{'id':0,'metrics':{n:good for n in m.NAMES}}, {'id':1,'metrics':{n:bad for n in m.NAMES}}]
    summary=m.aggregate(rows)['mouth_quality']
    assert summary['value']==30
    assert summary['coverage']==.5
    assert summary['measured_windows']==1
    assert summary['total_windows']==2
    assert summary['minimum_window']==0


def test_quality_reports_preserve_worst_frame_and_tail_percentile():
    r=m.distribution([80,70,10,75,None],5)
    assert r['worst_local_frame']==2 and r['minimum']==10
    assert r['p05']<20 and r['coverage']==.8


def test_lip_and_silent_opening_formulas_match_theval_without_missing_faces():
    rng=np.random.default_rng(123)
    points=rng.uniform(.2,.8,(25,478,3))
    points[:,33,:2]=[.25,.4];points[:,263,:2]=[.75,.4]
    speech=np.zeros(25,dtype=bool)
    actual=m.landmark_metrics(points,speech,np.ones(25))
    lips=points[:,m.LIPS,:2]*256
    distances=[]
    for i in range(len(m.LIPS)):
        for j in range(i+1,len(m.LIPS)):
            distances.append(np.linalg.norm(lips[:,i]-lips[:,j],axis=1))
    expected=np.std(np.array(distances).T,axis=0).mean()
    assert actual['lip_dynamics']['value']==pytest.approx(expected)
    opening=np.abs(points[:,m.UPPER,1]-points[:,m.LOWER,1]).mean(axis=1)/.5
    assert actual['silent_lip_stability']['value']==pytest.approx(np.median(np.abs(opening-opening.mean())))


def load_compare():
    import sys
    from unittest.mock import patch
    spec=importlib.util.spec_from_file_location('video_benchmark_compare',ROOT/'compare.py')
    module=importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules,{'metrics':m}):spec.loader.exec_module(module)
    return module


def comparison_fixture():
    def row(value,coverage=1):
        return {'id':0,'start_seconds':0,'end_seconds':1,'frames':25,
                'metrics':{n:m.observation(value,int(25*coverage),25) for n in m.NAMES}}
    baseline={'identity':{'video_sha256':'old'},'status':'complete','partial_run':False,'rows':[row(20)]}
    candidate={'identity':{'video_sha256':'new'},'status':'complete','partial_run':False,'rows':[row(25)]}
    tail={'start_frame':20,'end_frame':25,'roi':[0,0,100],
          'appearance_transition':{'assessed_frames':[True]*5,'review_frames':[], 'maximum_ratio_step':.1}}
    result={'datasets':{'source':{'identity':{'video_sha256':'source'}},'baseline':baseline,'candidate':candidate},
            'delivery_checks':{'handoffs':[tail]}}
    review={'video_sha256':'old','source_sha256':'source','handoffs':[tail]}
    for data in result['datasets'].values():
        data['identity'].update(policy=m.POLICY,model_sha256={'weight':'sha'},crop_size=512,fps=25,quality_report_sha256='audit')
    return result,review


def test_comparison_requires_exact_baseline_hash():
    result,review=comparison_fixture();review['video_sha256']='unrelated'
    with pytest.raises(ValueError,match='different video'):load_compare().compare(result,review)


def test_comparison_excludes_dropped_observations_instead_of_claiming_improvement():
    result,review=comparison_fixture()
    result['datasets']['candidate']['rows'][0]['metrics']['mouth_quality']=m.observation(90,24,25)
    compared=load_compare().compare(result,review)
    assert compared['metrics']['mouth_quality']['difference'] is None
    assert compared['metrics']['mouth_quality']['excluded_windows']==[0]
    assert compared['metrics']['face_quality']['difference']==5
    assert compared['quality_floor_pass'] is None
    assert compared['perceptual_quality_certified'] is False


def test_incomplete_handoff_measurement_is_not_a_pass():
    from copy import deepcopy
    result,review=comparison_fixture();result['delivery_checks']['handoffs']=deepcopy(result['delivery_checks']['handoffs'])
    result['delivery_checks']['handoffs'][0]['appearance_transition']['assessed_frames']=[False]*5
    compared=load_compare().compare(result,review)
    assert compared['handoffs'][0]['candidate_maximum_detail_step'] is None
    assert compared['handoffs'][0]['fully_assessed'] is False


def test_review_page_exposes_missing_scores_and_sync_uncertainty(tmp_path):
    import sys
    from unittest.mock import patch
    spec=importlib.util.spec_from_file_location('video_benchmark_report',ROOT/'report.py')
    module=importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules,{'metrics':m}):spec.loader.exec_module(module)
    result,review=comparison_fixture()
    for name,data in result['datasets'].items():
        if 'rows' not in data:data['rows']=result['datasets']['baseline']['rows']
        data['rows'][0]['metrics']['silent_lip_stability']=m.observation(None,0,0)
        data['aggregate']=m.aggregate(data['rows'])
        data.update(assessed_timeline_frames=25,total_video_frames=25,partial_run=False)
    result['delivery_checks'].update(summary={},syncnet=[{'reliable':False,'start_seconds':36,'end_seconds':39.52}])
    result.update(adaptations=['<unsafe>'],overall_score_reason='Uncalibrated',comparison=load_compare().compare(result,review))
    output=tmp_path/'review.html';module.render(result,output)
    text=output.read_text()
    assert 'Unassessed' in text and 'unreliable sync estimate; not a pass' in text
    assert '&lt;unsafe&gt;' in text and '<unsafe>' not in text
    assert 'Flagged transitions' in text and 'Fully assessed' in text


def test_comparison_rejects_different_model_versions():
    result,review=comparison_fixture()
    result['datasets']['candidate']['identity']['model_sha256']={'weight':'new-model'}
    with pytest.raises(ValueError,match='model versions differ'):load_compare().compare(result,review)
