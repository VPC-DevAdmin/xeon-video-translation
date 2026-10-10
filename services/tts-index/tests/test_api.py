from types import SimpleNamespace
from pathlib import Path
import pytest
from fastapi.testclient import TestClient
from app import main


@pytest.fixture
def client(tmp_path,monkeypatch):
    monkeypatch.setenv('JOB_ARTIFACTS_DIR',str(tmp_path))
    def render(req):
        Path(req.output_path).write_bytes(b'complete-wav')
        return {'policy':main.POLICY}
    monkeypatch.setattr(main,'_engine',SimpleNamespace(render=render,gpu='test',gpu_uuid='GPU-7',audit=lambda:{'gpt':'cuda'}))
    return TestClient(main.app)


def request(tmp_path):
    path=tmp_path/'ref.wav';path.write_bytes(b'reference')
    return {'text':'Soy Chris Branch de Vector Path.','language':'es','reference_path':str(path),
            'output_path':str(tmp_path/'out.wav')}


def test_isolated_service_controls_and_cuda_identity(client,tmp_path):
    assert client.get('/ready').json()['gpu_uuid']=='GPU-7'
    payload=request(tmp_path);payload.update(duration_factor=.95,emotion_vector=[.15,0,0,0,0,0,0,.3])
    assert client.post('/synthesize',json=payload).status_code==200


@pytest.mark.parametrize('controls',[{'duration_factor':.49},{'language':'de'},{'emotion_strength':float('inf')},
    {'emotion_vector':[0]*7},{'emotion_vector':[0]*7+[2]},{'text':'   '},{'use_emo_text':True}])
def test_invalid_controls_fail(client,tmp_path,controls):
    payload=request(tmp_path);payload.update(controls)
    if controls.get('emotion_strength')==float('inf'):
        from pydantic import ValidationError
        with pytest.raises(ValidationError):main.Request.model_validate_json(__import__('json').dumps(payload))
    else:assert client.post('/synthesize',json=payload).status_code==422


def test_paths_overwrites_and_emotion_conflict_fail(client,tmp_path):
    payload=request(tmp_path);payload['output_path']=payload['reference_path']
    assert client.post('/synthesize',json=payload).status_code==400
    payload=request(tmp_path);payload['reference_path']='/etc/passwd'
    assert client.post('/synthesize',json=payload).status_code==400
    payload=request(tmp_path);payload.update(emotion_reference_path=payload['reference_path'],emotion_vector=[0]*8)
    assert client.post('/synthesize',json=payload).status_code==422


def test_reference_symlinks_cannot_escape(client,tmp_path):
    link=tmp_path/'link.wav';link.symlink_to('/etc/passwd')
    payload=request(tmp_path);payload['reference_path']=str(link)
    assert client.post('/synthesize',json=payload).status_code==400
