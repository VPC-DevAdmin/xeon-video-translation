import copy
import importlib.util
import json
from pathlib import Path
import sys
import types
import time
import subprocess
import shutil
import io
import urllib.error
import pytest

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.detail_candidates import plan,prepare,run,review,ltx_trial


def test_worker_http_failure_keeps_bounded_diagnostic(monkeypatch):
    def failed(*args,**kwargs):
        raise urllib.error.HTTPError('http://worker',500,'failure',{},
            io.BytesIO(b'{"detail":"Missing soundfile"}'+b'x'*6000))
    monkeypatch.setattr(run.urllib.request,'urlopen',failed)
    with pytest.raises(RuntimeError,match='Missing soundfile') as caught:
        run.request('http://worker',{})
    assert len(str(caught.value))<4200


@pytest.fixture
def suite(tmp_path):
    video=tmp_path/'source.mp4';video.write_bytes(b'source')
    audio=tmp_path/'speech.wav';audio.write_bytes(b'accepted-waveform')
    return prepare.prepare([{'id':'turn','payload':{'video_path':str(video),'audio_path':str(audio),
        'output_start_frame':0,'output_end_frame':25,'face_track_identity':1}}],tmp_path,tmp_path/'results')


def test_sealed_inputs_and_controls_cannot_change(suite):
    assert plan.validate(suite)
    v=copy.deepcopy(suite);v['variants'][1]['controls']['audio_path']='/new.wav'
    with pytest.raises(ValueError,match='override'):plan.validate(v)
    Path(suite['cases'][0]['payload']['audio_path']).write_bytes(b'new speech')
    with pytest.raises(ValueError,match='changed'):plan.validate(suite)


def test_inputs_must_be_outside_results_and_no_duplicate_names(suite):
    v=copy.deepcopy(suite);v['output_dir']=str(Path(v['cases'][0]['payload']['video_path']).parent/'source.mp4')
    with pytest.raises(ValueError,match='immutable'):plan.validate(v)
    v=copy.deepcopy(suite);v['variants'][1]['id']='baseline'
    with pytest.raises(ValueError,match='Duplicate'):plan.validate(v)


def test_gpu_two_is_rejected_before_any_request(monkeypatch):
    calls=[];monkeypatch.setattr(run,'request',lambda *a,**k:calls.append(a))
    with pytest.raises(ValueError,match='GPU 2'):run.workers_valid([{'url':'http://worker','gpu_uuid':'GPU-2','gpu_index':2,'lease_confirmed':True}],'visual')
    assert not calls


def test_reserved_uuid_cannot_be_disguised_by_different_index():
    inventory={'captured_unix':time.time(),'gpus':{'2':'GPU-reserved','7':'GPU-7'}}
    with pytest.raises(ValueError,match='reserved'):
        run.inventory_valid([{'gpu_index':7,'gpu_uuid':'GPU-reserved'}],inventory)
    run.inventory_valid([{'gpu_index':7,'gpu_uuid':'GPU-7'}],inventory)
    inventory['captured_unix']-=301
    with pytest.raises(ValueError,match='fresh'):run.inventory_valid([],inventory)


def test_uuid_and_frozen_release_must_match(monkeypatch):
    worker={'url':'http://worker','gpu_uuid':'GPU-7','gpu_index':7,'lease_confirmed':True}
    monkeypatch.setattr(run,'request',lambda *a,**k:{'status':'ok','cpu_offload':False,'gpu_uuid':'GPU-6'})
    with pytest.raises(ValueError,match='UUID'):run.workers_valid([worker],'visual')
    monkeypatch.setattr(run,'request',lambda *a,**k:{'status':'ok','cpu_offload':False,'gpu_uuid':'GPU-7'})
    with pytest.raises(ValueError,match='frozen'):run.workers_valid([worker],'visual')


def test_torch_uuid_without_nvidia_smi_display_prefix(monkeypatch):
    uuid='b0c8474d-c2a4-c35d-36a6-51806531856a'
    worker={'url':'http://worker','gpu_uuid':'GPU-'+uuid,'gpu_index':7,'lease_confirmed':True}
    ready={'status':'ok','cpu_offload':False,'gpu_uuid':uuid,'source_revision':run.TBDUB_SOURCE,
           'checkpoint_sha256':run.TBDUB_CHECKPOINT,'steps':2,'variant':'student',
           'compositing_policy':'head-union-exterior-cuda-v2',
           'quality_capabilities':['aligned-source-texture-v1','source-detail-ablation-v1']}
    monkeypatch.setattr(run,'request',lambda *a,**k:ready)
    run.workers_valid([worker],'visual')
    ready['gpu_uuid']='42949d99-15f1-84f4-6ce9-10e23522de5e'
    with pytest.raises(ValueError,match='UUID'):run.workers_valid([worker],'visual')


def test_failed_candidate_is_recorded_without_fallback(suite,tmp_path,monkeypatch):
    def failed(*a,**k):raise RuntimeError('CUDA out of memory')
    monkeypatch.setattr(run,'request',failed)
    row=run.execute({'url':'http://worker'},suite['cases'][0],suite['variants'][0],suite,tmp_path/'results')
    assert row['status']=='failed' and 'out of memory' in row['error'] and 'output_path' not in row
    assert json.loads((tmp_path/'results/turn/baseline/result.json').read_text())['status']=='failed'


def ratings_data(suite):
    rows=[{'case':'turn','variant':v['id'],'status':'complete','output_sha256':str(i)*64} for i,v in enumerate(suite['variants'])]
    key=[{'case':'turn','label':chr(65+i),'variant':r['variant'],'output_sha256':r['output_sha256']} for i,r in enumerate(rows)]
    ratings=[{'case':'turn','label':k['label'],'output_sha256':k['output_sha256'],'reviewer':person,
        'ratings':{d:3 if k['variant']=='baseline' else 4 for d in review.DIMENSIONS}}
        for k in key for person in ('one','two')]
    return {'policy':plan.POLICY,'rows':rows},key,ratings


def test_paired_human_review_never_promotes_production(suite):
    result,key,ratings=ratings_data(suite);report=review.assess(suite,result,key,ratings)
    assert not report['production_promotion']
    assert all(r['recommended_for_further_testing'] for r in report['comparisons'])
    # One worse lip rating must not be hidden by improvements elsewhere.
    ratings[2]['ratings']['lip_sync']=2
    report=review.assess(suite,result,key,ratings)
    assert not next(r for r in report['comparisons'] if r['variant']=='detail')['recommended_for_further_testing']


def test_missing_ratings_and_wrong_hash_cannot_pass(suite):
    result,key,ratings=ratings_data(suite)
    report=review.assess(suite,result,key,ratings[:3])
    assert not any(r['recommended_for_further_testing'] for r in report['comparisons'])
    ratings[0]['output_sha256']='f'*64
    with pytest.raises(ValueError,match='bytes'):review.assess(suite,result,key,ratings)


def test_ltx_rejects_silent_frame_truncation_and_reserved_gpu(tmp_path):
    cfg={'model_family':'LTX-2.3','dubit_revision':ltx_trial.DUBIT_REVISION,'single_speaker_confirmed':True,
        'gpu_index':7,'gpu_uuid':'GPU-7','lease_confirmed':True,'frames':89,'width':1024,'height':576,
        'dialogue':'Hola, buenos días.','language':'Spanish','jobs_root':str(tmp_path),
        'source_video':str(tmp_path/'source.mp4'),'output_video':str(tmp_path/'new.mp4'),
        'models':{k:'/models/'+k for k in ('checkpoint','gemma_root','spatial_upsampler','dubit_lora')}}
    argv=ltx_trial.command(cfg)
    assert argv[argv.index('--offload')+1]=='none' and '--enhance-prompt' not in argv
    cfg['frames']=90
    with pytest.raises(ValueError,match='drop frames'):ltx_trial.command(cfg)
    cfg['frames']=89;cfg['gpu_index']=2
    with pytest.raises(ValueError,match='reserved'):ltx_trial.command(cfg)


def test_ltx_physical_assignment_survives_container_remapping():
    inventory={'captured_unix':time.time(),'gpus':{str(i):f'GPU-{i}' for i in range(8)}}
    config={'gpu_index':7,'gpu_uuid':'GPU-7'}
    assert ltx_trial.visible_gpu_index(config,inventory,{0:'GPU-7'})==0
    assert ltx_trial.visible_gpu_index(config,inventory,{i:f'GPU-{i}' for i in range(8)})==7
    with pytest.raises(ValueError,match='reserved'):
        ltx_trial.visible_gpu_index({'gpu_index':7,'gpu_uuid':'GPU-2'},inventory,{0:'GPU-2'})
    with pytest.raises(ValueError,match='reserved'):
        ltx_trial.visible_gpu_index({'gpu_index':2,'gpu_uuid':'GPU-2'},inventory,{0:'GPU-2'})
    with pytest.raises(ValueError,match='mismatch'):
        ltx_trial.visible_gpu_index({'gpu_index':6,'gpu_uuid':'GPU-7'},inventory,{0:'GPU-7'})
    with pytest.raises(ValueError,match='visible'):
        ltx_trial.visible_gpu_index(config,inventory,{0:'GPU-6'})
    with pytest.raises(ValueError,match='uniquely'):
        ltx_trial.visible_gpu_index(config,inventory,{0:'GPU-7',1:'GPU-7'})


@pytest.mark.parametrize('change', ['stale','future','missing','duplicate','invalid_timestamp'])
def test_ltx_rejects_untrustworthy_host_inventory(change):
    inventory={'captured_unix':time.time(),'gpus':{str(i):f'GPU-{i}' for i in range(8)}}
    if change=='stale':inventory['captured_unix']-=301
    elif change=='future':inventory['captured_unix']+=30
    elif change=='missing':del inventory['gpus']['2']
    elif change=='duplicate':inventory['gpus']['2']='GPU-7'
    else:inventory['captured_unix']='today'
    with pytest.raises(ValueError):
        ltx_trial.visible_gpu_index({'gpu_index':7,'gpu_uuid':'GPU-7'},inventory,{0:'GPU-7'})


def test_complete_media_pipeline_mux_and_blind_review(suite,tmp_path,monkeypatch):
    if shutil.which('ffmpeg') is None:pytest.skip('FFmpeg required for media contract integration')
    video=Path(suite['cases'][0]['payload']['video_path']);audio=Path(suite['cases'][0]['payload']['audio_path'])
    subprocess.run(['ffmpeg','-v','error','-y','-f','lavfi','-i','testsrc2=size=128x128:rate=25:duration=1',
        '-c:v','libx264',str(video)],check=True)
    subprocess.run(['ffmpeg','-v','error','-y','-f','lavfi','-i','sine=frequency=220:duration=1','-c:a','pcm_s16le',str(audio)],check=True)
    for key in ('video_path','audio_path'):suite['cases'][0]['sha256'][key]=plan.digest(suite['cases'][0]['payload'][key])
    worker={'url':'http://mock-worker','gpu_index':7,'gpu_uuid':'GPU-7','lease_confirmed':True}
    ready={'status':'ok','cpu_offload':False,'gpu_uuid':'GPU-7','source_revision':run.TBDUB_SOURCE,
        'checkpoint_sha256':run.TBDUB_CHECKPOINT,'steps':2,'variant':'student','compositing_policy':'head-union-exterior-cuda-v2',
        'quality_capabilities':['aligned-source-texture-v1','source-detail-ablation-v1']}
    def mock_service(url,payload=None,**kwargs):
        if url.endswith('/ready'):return ready
        shutil.copyfile(video,payload['output_path'])
        report={'cpu_offload':False,'source_revision':run.TBDUB_SOURCE,'checkpoint_sha256':run.TBDUB_CHECKPOINT,
            'frames':25,'seed':payload['seed'],'encoded_diagnostics':{'video_sha256':plan.digest(payload['output_path'])},
            'source_detail':{'strength':payload.get('source_detail_strength',0),'rows':[{'protected_pixels_changed':0}]}}
        return {'status':'ok','output_path':payload['output_path'],'report':report}
    monkeypatch.setattr(run,'request',mock_service)
    results=run.run(suite,[worker],inventory={'captured_unix':time.time(),'gpus':{'2':'GPU-reserved','7':'GPU-7'}})
    assert all(r['status']=='complete' for r in results['rows'])
    assert len({r['fixed_audio_sha256'] for r in results['rows']})==1
    page=(tmp_path/'results/review.html').read_text()
    assert 'alternate-seed' not in page and 'review-media/' in page
    template=json.loads((tmp_path/'results/ratings-template.json').read_text())
    assert all('variant' not in row for row in template)
    assert all(run.media_frames(row['playable_path'])==25 for row in results['rows'])


def test_mixed_voice_engines_validate_without_mutating_text(suite):
    voice=copy.deepcopy(suite);voice['kind']='voice'
    c=voice['cases'][0];c['payload']={'reference_path':c['payload']['audio_path'],'text':'Hola, buenos días.','language':'es'}
    c['sha256']={'reference_path':plan.digest(c['payload']['reference_path'])}
    voice['variants']=[{'id':'baseline','engine':'moss','controls':{'style':'conversational'}},
        {'id':'index','engine':'index','controls':{'duration_factor':1,'emotion_vector':[.1,0,0,0,0,0,0,.2]}}]
    assert plan.validate(voice)
    voice['variants'][1]['controls']['text']='Something else'
    with pytest.raises(ValueError,match='override'):plan.validate(voice)
