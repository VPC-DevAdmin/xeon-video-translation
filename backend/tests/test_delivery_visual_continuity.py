import copy
import json
import pytest
from app.options import JobOptions,enhancement_options
from app.pipeline import delivery_visual,render_continuity,render_review


def test_new_controls_remain_off_and_require_dependencies():
    assert enhancement_options(JobOptions().model_dump())=={}
    for control in ('stabilize_matte','motion_continuity'):
        with pytest.raises(ValueError,match='shot-aware'):
            JobOptions(translation_profile='quality',quality_enhancements={control:True})
    with pytest.raises(ValueError,match='encoded video checks'):
        JobOptions(translation_profile='quality',quality_enhancements={'retake_trials':3})
    valid=JobOptions(translation_profile='quality',quality_enhancements={
        'boundary_planning':True,'motion_continuity':True,'encoded_video_checks':True,'retake_trials':3})
    assert valid.quality_enhancements.motion_continuity


def test_benchmark_seed_plan_resolves_before_cache_fingerprinting():
    from app.pipeline.streaming import frozen_window_seed
    opts={'seed':42,'face_track_identity':1,'face_track_offset_frames':2500,
        'frozen_window_seeds':{'1:2500':1051}}
    assert frozen_window_seed(opts)=={'seed':1051,'face_track_identity':1,'face_track_offset_frames':2500}
    assert opts['seed']==42
    with pytest.raises(ValueError,match='cover'):
        frozen_window_seed({**opts,'face_track_offset_frames':2501})


def test_final_window_mapping_strips_render_context_on_exact_frame_grid():
    row={'start':2.,'end':4.,'audit':{'output_start_frame':10,'output_end_frame':60,'frames':50,
        'roi':[10,20,100],'frame_rois':[[i,20,100] for i in range(70)]}}
    mapped=delivery_visual.windows_for({'windows':[row]})[0]
    assert (mapped['start_frame'],mapped['end_frame'])==(50,100)
    assert mapped['frame_rois'][0]==[10,20,100] and mapped['frame_rois'][-1]==[59,20,100]
    broken=copy.deepcopy(row);broken['audit']['frames']=49
    with pytest.raises(ValueError,match='frame grids'):delivery_visual.windows_for({'windows':[broken]})
    broken=copy.deepcopy(row);broken['audit']['frame_rois']=[]
    with pytest.raises(ValueError,match='Incomplete'):delivery_visual.windows_for({'windows':[broken]})


def test_generated_context_resets_at_cuts_and_caches_actual_previous_bytes(tmp_path):
    previous=tmp_path/'previous.mp4';previous.write_bytes(b'first-render')
    a=render_continuity.payload(previous,0.,8.,7.6,0,'source',[])
    assert a['motion_context_start_frame']==185 and a['motion_face_identity']==0
    assert 'motion_context_path' not in render_continuity.cache_identity(a)
    previous.write_bytes(b'new-render')
    b=render_continuity.payload(previous,0.,8.,7.6,0,'source',[])
    assert a['motion_context_sha256']!=b['motion_context_sha256']
    assert render_continuity.payload(previous,0.,8.,7.6,0,'source',[190])=={}
    assert render_continuity.payload(previous,0.,8.,.1,0,'source',[])=={}
    assert render_continuity.payload(previous,0.,8.,7.6,None,'source',[])=={}
    assert render_continuity.payload(previous,0.,8.,8.1,0,'source',[])=={}


def audit(offset=2):
    return {'temporal_diagnostics':{'review_frames':[]},'encoded_diagnostics':{
        'policy':'cuda-export-video-qc-v1','scope':'decoded_full_scene','device':'cuda','cpu_offload':False,'frames':200,
        'temporal_diagnostics':{'review_frames':[]},
        'appearance_diagnostics':{'chin_texture_review_frames':[],'upper_face_review_frames':[],
            'chin_texture_assessed':True,
            'chin_texture_ratio_median':1.,'upper_face_delta_mean':3.},
        'background_diagnostics':{'review_frames':[],'maximum_channel_bias':.1},
        'learned_diagnostics':{'policy':'cuda-video-qc-v1','cpu_offload':False,'flow_excess_mean':.01,
            'sync':{'offset_frames':offset,'min_distance':5.,'confidence':4.,'mouth_motion':1.,'reliable':True}}}}


def test_encoded_ranking_cannot_buy_sync_with_beard_background_or_motion_regression():
    original=audit();candidate=audit(0)
    assert render_review.encoded_better(original,candidate)
    for mutate in (lambda d:d['appearance_diagnostics'].update(chin_texture_ratio_median=.5),
                   lambda d:d['appearance_diagnostics'].update(upper_face_delta_mean=20.),
                   lambda d:d['appearance_diagnostics'].update(chin_texture_assessed=False),
                   lambda d:d['background_diagnostics'].update(maximum_channel_bias=4.),
                   lambda d:d['temporal_diagnostics'].update(review_frames=[2]),
                   lambda d:d.update(cpu_offload=True),
                   lambda d:d['learned_diagnostics']['sync'].update(confidence=1.)):
        changed=copy.deepcopy(candidate);mutate(changed['encoded_diagnostics'])
        assert not render_review.encoded_better(original,changed)
    assert not render_review.encoded_better(original,{'temporal_diagnostics':{}})


def test_final_visual_review_rejects_wrong_artifact_hash(tmp_path,monkeypatch):
    from app.pipeline._lipsync import tbdub_client
    for name in ('input.mp4','final.mp4','delivery_audio.wav'):(tmp_path/name).write_bytes(b'content')
    report={'windows':[{'start':0.,'end':1.,'audit':{'output_start_frame':0,'output_end_frame':25,'frames':25,'roi':[0,0,100]}}]}
    (tmp_path/'quality_report.json').write_text(json.dumps(report))
    monkeypatch.setattr(delivery_visual,'export_source',lambda *a:tmp_path/'input.mp4')
    monkeypatch.setattr(tbdub_client,'review_video',lambda *a,**k:{'policy':'cuda-export-video-qc-v1',
        'scope':'decoded_full_scene','device':'cuda','cpu_offload':False,'video_sha256':'wrong'})
    with pytest.raises(RuntimeError,match='exact delivery artifacts'):delivery_visual.review(tmp_path,tmp_path/'final.mp4')


def test_native_rate_source_reconstruction_matches_render_core_seeks(tmp_path,monkeypatch):
    import subprocess
    from app.config import settings
    from app.pipeline import streaming
    from app.pipeline.delivery_review import video_packets
    monkeypatch.setattr(settings,'device','cpu');monkeypatch.setattr(settings,'video_encoder','libx264')
    source=tmp_path/'input.mp4';final=tmp_path/'final.mp4'
    subprocess.run(['ffmpeg','-v','error','-y','-f','lavfi','-i','testsrc2=size=160x120:rate=60000/1001:duration=2',
        '-c:v','libx264',str(source)],check=True)
    streaming._cut_frames(source,0.,2.,2.,final,lossless=True)
    report={'windows':[{'start':0.,'end':1.,'audit':{'output_start_frame':0,'output_end_frame':25}},
        {'start':1.,'end':2.,'audit':{'output_start_frame':10,'output_end_frame':35}}]}
    reconstructed=delivery_visual.export_source(tmp_path,final,report)
    expected=tmp_path/'expected.mp4';context=tmp_path/'context.mp4'
    streaming._cut_frames(source,.6,2.,2.,context,lossless=True)
    from app.pipeline.windowed import encode
    encode(['-i',context,'-an','-vf','trim=start_frame=10:end_frame=35,setpts=PTS-STARTPTS'],expected,lossless=True)
    assert video_packets(reconstructed)['frames']==50
    def rgb(path,filter):
        return subprocess.check_output(['ffmpeg','-v','error','-i',str(path),'-vf',filter,'-f','rawvideo','-pix_fmt','rgb24','-'])
    assert rgb(reconstructed,'trim=start_frame=25')==rgb(expected,'null')
    monkeypatch.setattr(streaming,'_cut_frames',lambda *a,**kw:pytest.fail('Source cache should be reused'))
    assert delivery_visual.export_source(tmp_path,final,report)==reconstructed
    source.write_bytes(source.read_bytes()+b'changed-source')
    with pytest.raises(pytest.fail.Exception,match='Source cache should be reused'):
        delivery_visual.export_source(tmp_path,final,report)


def test_delivered_clause_gate_checks_encoded_audio_and_preserves_failure_evidence(tmp_path,monkeypatch):
    import numpy as np
    import soundfile as sf
    from app.pipeline import delivery_review,speech_candidates
    sf.write(tmp_path/'delivery_audio.wav',np.zeros(2*24000),24000)
    (tmp_path/'translation.json').write_text(json.dumps({'target_language':'es'}))
    final=tmp_path/'final.mp4';final.write_bytes(b'encoded')
    plan={'text':'Uno aquí. Dos aquí.','anchors':[{'target_word_end':2,'end':.8},{'target_word_end':4,'end':1.8}]}
    row={'spoken_start':0.,'source_start':0.,'speech_seconds':2.,'text':plan['text'],'clause_plan':plan}
    (tmp_path/'quality_report.json').write_text(json.dumps({'speech_timing':[row]}))
    monkeypatch.setattr(delivery_review,'video_packets',lambda p:{'seconds':2.,'fps':25,'frames':50})
    monkeypatch.setattr(delivery_review.subprocess,'run',lambda *a,**k:None)
    words=[{'text':'Uno','end':.3},{'text':'aquí.','end':1.6},{'text':'Dos','end':1.8},{'text':'aquí.','end':2.}]
    monkeypatch.setattr(speech_candidates,'verify',lambda *a,**k:{'passed':True,'review_required':False,'qwen':{'words':words}})
    with pytest.raises(RuntimeError,match='internal clause timing failures'):delivery_review.review(tmp_path,final)
    saved=json.loads((tmp_path/'delivery_review.json').read_text())
    assert saved['clause_timing_failed_lines']==1 and saved['lines'][0]['clause_timing']['anchors'][0]['error_seconds']==.8


def test_outgoing_face_review_includes_tail_endpoint_during_other_speakers_core():
    report={'face_settling_tails':[{'start':1.8,'end':2.16,'roi':[161,0,466]},
        {'start':3.76,'end':4.12,'roi':[1370,133,462]}]}
    rows=delivery_visual.handoffs_for(report,3001)
    assert rows[0]['start_frame']==43 and rows[0]['end_frame']==56
    assert rows[0]['roi']==[161,0,466]
    assert rows[1]['start_frame']==92 and rows[1]['end_frame']==105
    with pytest.raises(ValueError):delivery_visual.handoffs_for(report,53)
