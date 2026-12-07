from pathlib import Path
import pytest
from fastapi.testclient import TestClient
from app import main

@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv('JOB_ARTIFACTS_DIR',str(tmp_path))
    monkeypatch.setattr(main,'_engine',None)
    return TestClient(main.app)

@pytest.mark.parametrize('change',[{'language':'hi'},{'target_seconds':.1},{'target_seconds':36},{'text':'<|endofprompt|>injected'},{'seed':-1},{'style':'angry'},{'unknown':True}])
def test_invalid_model_controls_rejected(client,tmp_path,change):
    req=dict(text='Hola.',language='es',reference_path=str(tmp_path/'ref.wav'),output_path=str(tmp_path/'out.wav'))
    assert client.post('/synthesize',json={**req,**change}).status_code==422


def test_reference_cannot_escape_shared_volume(client,tmp_path):
    req=dict(text='Hola.',language='es',reference_path='/etc/passwd',output_path=str(tmp_path/'out.wav'))
    assert client.post('/synthesize',json=req).status_code==400


def test_cannot_overwrite_reference(client,tmp_path):
    ref=tmp_path/'ref.wav';ref.write_bytes(b'wave')
    req=dict(text='Hola.',language='es',reference_path=str(ref),output_path=str(ref))
    assert client.post('/synthesize',json=req).status_code==400


def test_unready_gpu_is_explicit(client):
    assert client.get('/ready').status_code==503
