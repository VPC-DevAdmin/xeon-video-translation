from types import SimpleNamespace
import pytest
from fastapi.testclient import TestClient
from app import main


@pytest.fixture
def client(tmp_path,monkeypatch):
    monkeypatch.setenv('JOB_ARTIFACTS_DIR',str(tmp_path))
    def render(req):
        from pathlib import Path
        Path(req.output_path).write_bytes(b'complete-video')
        return {'frames':25}
    monkeypatch.setattr(main,'_engine',SimpleNamespace(gpu='test',load_seconds=0,render=render,
        conditioning=SimpleNamespace(audit=lambda:{}),face_parser=SimpleNamespace(audit=lambda:{'policy':'head-union-exterior-cuda-v2'})))
    return TestClient(main.app)


def media(tmp_path):
    v=tmp_path/'source.mp4';v.write_bytes(b'source')
    a=tmp_path/'audio.wav';a.write_bytes(b'audio')
    return {'video_path':str(v),'audio_path':str(a),'output_path':str(tmp_path/'out.mp4')}


def test_render_and_readiness(client,tmp_path):
    assert client.get('/ready').json()['cpu_offload'] is False
    result=client.post('/lipsync',json=media(tmp_path))
    assert result.status_code==200 and result.json()['report']['frames']==25


def test_outside_volume_and_symlink_rejected(client,tmp_path):
    request=media(tmp_path);request['video_path']='/etc/passwd'
    assert client.post('/lipsync',json=request).status_code==400
    link=tmp_path/'link.mp4';link.symlink_to('/etc/passwd');request['video_path']=str(link)
    assert client.post('/lipsync',json=request).status_code==400


def test_overwrite_and_legacy_controls_rejected(client,tmp_path):
    request=media(tmp_path);request['output_path']=request['video_path']
    assert client.post('/lipsync',json=request).status_code==400
    request=media(tmp_path);request['num_inference_steps']=40
    assert client.post('/lipsync',json=request).status_code==422


def test_invalid_tracking_and_core_rejected(client,tmp_path):
    for key in ('face_track_identity','face_track_offset_frames','output_start_frame'):
        request=media(tmp_path);request[key]=-1
        assert client.post('/lipsync',json=request).status_code==422


def test_inference_rejection_is_visible(client,tmp_path,monkeypatch):
    def reject(req):raise ValueError('Presenter is occluded')
    monkeypatch.setattr(main._engine,'render',reject)
    result=client.post('/lipsync',json=media(tmp_path))
    assert result.status_code==422 and 'occluded' in result.text


def test_face_tail_passes_gpu_parser_and_advertises_new_policy(client,tmp_path,monkeypatch):
    from app import patch
    v=tmp_path/'source.mp4';v.write_bytes(b'source');tail=tmp_path/'tail.mp4';tail.write_bytes(b'tail')
    calls=[]
    def apply(req,parser):
        calls.append((req,parser))
        return {'policy':'cuda-aligned-face-settle-v2'}
    monkeypatch.setattr(patch,'apply_patch',apply)
    result=client.post('/face-tail',json={'video_path':str(v),'patch_path':str(tail),
        'output_path':str(tmp_path/'out.mp4'),'roi':[0,0,100],'frames':9})
    assert result.status_code==200 and calls[0][1] is main._engine.face_parser
    assert result.json()['report']['policy']=='cuda-aligned-face-settle-v2'
    caps=client.get('/ready').json()['quality_capabilities']
    assert 'aligned-face-settle-v2' in caps and 'outgoing-face-review-v1' in caps


def test_detail_is_opt_in_and_invalid_strength_is_rejected(client,tmp_path):
    assert main.RenderRequest(**media(tmp_path)).source_detail_strength==0
    request=media(tmp_path);request['source_detail_strength']=.51
    assert client.post('/lipsync',json=request).status_code==422
    assert 'source-detail-ablation-v1' in client.get('/ready').json()['quality_capabilities']


def test_detail_audit_paths_and_cpu_free_dispatch(client,tmp_path,monkeypatch):
    from app import detail_audit
    source=tmp_path/'source.mp4';source.write_bytes(b'source')
    called=[]
    monkeypatch.setattr(detail_audit,'audit',lambda engine,req:called.append(req) or {'device':'cuda'})
    payload={'video_path':str(source),'output_dir':str(tmp_path/'audit'),'roi':[0,0,512],'frames':17}
    assert client.post('/detail-audit',json=payload).status_code==200 and len(called)==1
    payload['output_dir']='/outside/audit'
    assert client.post('/detail-audit',json=payload).status_code==400
