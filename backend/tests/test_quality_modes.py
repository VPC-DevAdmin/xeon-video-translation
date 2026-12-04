import json
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from app.api import jobs
from app.config import settings
from app.main import app
from app.pipeline import orchestrator as o
from app.pipeline._lipsync import latentsync_client


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "job_artifacts_dir", tmp_path)
    monkeypatch.setattr(settings, "min_free_disk_mb", 0)
    monkeypatch.setattr(settings, "auth_tokens_json", "{}")
    monkeypatch.setattr(jobs, "_kickoff", lambda *a: None)
    o._shutting_down = False
    for values in (o._jobs, o._queues, o._lanes, o._tasks):
        values.clear()
    yield
    for values in (o._jobs, o._queues, o._lanes, o._tasks):
        values.clear()


@pytest.mark.parametrize("mode", ["fast", "quality", "stream"])
def test_submission_persists_render_settings(mode):
    client = TestClient(app)
    response = client.post(
        "/jobs",
        data={"target_language": "es", "mode": mode},
        files={"video": ("clip.mp4", b"test")},
    )
    assert response.status_code == 201, response.text
    state = o.get_job(response.json()["job_id"])
    assert state.lipsync_backend == "tbdub"
    assert state.lipsync_quality == {"seed": 42}
    assert state.options["translation_profile"] == ("quality" if mode == "quality" else "fast")


@pytest.mark.parametrize("value", ["0", "101", "1.5", "abc"])
def test_invalid_steps_rejected(value):
    response = TestClient(app).post(
        "/jobs",
        data={"target_language": "es", "mode": "quality", "latentsync_steps": value},
        files={"video": ("clip.mp4", b"test")},
    )
    assert response.status_code == 422


def test_explicit_settings_override_preset():
    client = TestClient(app)
    response = client.post(
        "/jobs",
        data={
            "target_language": "es",
            "mode": "quality",
            "lipsync_backend": "latentsync",
            "latentsync_steps": "50",
            "latentsync_guidance": "0",
            "latentsync_seed": "0",
        },
        files={"video": ("clip.mp4", b"test")},
    )
    state = o.get_job(response.json()["job_id"])
    assert state.lipsync_quality == {"num_inference_steps": 50, "guidance_scale": 0.0, "seed": 0, "preserve_texture": True}


def test_quality_upload_resolves_verified_voice_and_keeps_explicit_choice(monkeypatch):
    monkeypatch.setattr(settings, 'tts_speech_qc_enabled', True)
    client = TestClient(app)
    response = client.post('/jobs', data={'target_language':'es','mode':'quality','tts_backend':'auto'},
                           files={'video':('new.mp4',b'fixture')})
    assert response.status_code == 201, response.text
    assert o.get_job(response.json()['job_id']).tts_backend == 'moss'
    response = client.post('/jobs', data={'target_language':'es','mode':'quality','tts_backend':'xtts'},
                           files={'video':('new.mp4',b'fixture')})
    assert o.get_job(response.json()['job_id']).tts_backend == 'xtts'


@pytest.mark.parametrize(
    "fast_url, tier, expected",
    [
        ("http://fast", "fast", "http://fast/lipsync"),
        ("", "fast", "http://batch/lipsync"),
        ("http://fast", None, "http://batch/lipsync"),
    ],
)
def test_independent_renderer_routing(tmp_path, monkeypatch, fast_url, tier, expected):
    monkeypatch.setattr(settings, "latentsync_service_url", "http://batch")
    monkeypatch.setattr(settings, "latentsync_fast_service_url", fast_url)
    result = MagicMock()
    result.__enter__.return_value.read.return_value = b'{"status":"ok"}'
    calls = []

    def urlopen(request, **kwargs):
        calls.append(request)
        return result

    monkeypatch.setattr(latentsync_client.urllib.request, "urlopen", urlopen)
    out = tmp_path / "out.mp4"
    out.write_bytes(b"rendered")
    latentsync_client.run(
        tmp_path / "video",
        tmp_path / "audio",
        out,
        quality_overrides={"service_tier": tier, "num_inference_steps": 10},
    )
    assert calls[0].full_url == expected
    assert json.loads(calls[0].data)["num_inference_steps"] == 10
    assert "service_tier" not in json.loads(calls[0].data)


def test_face_track_keys_forwarded_to_latentsync(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "latentsync_service_url", "http://batch")
    result = MagicMock()
    result.__enter__.return_value.read.return_value = b'{"status":"ok"}'
    calls = []
    monkeypatch.setattr(latentsync_client.urllib.request, "urlopen", lambda request, **kw: calls.append(request) or result)
    out = tmp_path / "out.mp4"
    out.write_bytes(b"rendered")
    latentsync_client.run(tmp_path / "video", tmp_path / "audio", out,
                          quality_overrides={"face_track_source": "/jobs/x/input.mov", "face_track_offset_frames": 400})
    payload = json.loads(calls[0].data)
    assert payload["face_track_source"] == "/jobs/x/input.mov" and payload["face_track_offset_frames"] == 400


def test_tbdub_forwards_tracking_and_core_without_legacy_controls(tmp_path,monkeypatch):
    from app.pipeline._lipsync import tbdub_client
    out=tmp_path/'out.mp4';out.write_bytes(b'video')
    contract={'checkpoint_sha256':tbdub_client.CHECKPOINT_SHA256,'source_revision':tbdub_client.SOURCE_REVISION,
              'steps':2,'variant':'student','cpu_offload':False,
              'compositing_policy':tbdub_client.COMPOSITING_POLICY,'face_parser':{'device':'cuda'}}
    calls=[]
    def respond(req,**kw):
        response=MagicMock()
        if isinstance(req,str):
            response.__enter__.return_value.read.return_value=json.dumps(contract).encode()
        else:
            calls.append((req,kw))
            response.__enter__.return_value.read.return_value=json.dumps({'status':'ok','report':contract}).encode()
        return response
    monkeypatch.setattr(tbdub_client.urllib.request,'urlopen',respond)
    tbdub_client.run(tmp_path/'source.mp4',tmp_path/'voice.wav',out,quality_overrides={
        'face_track_identity':0,'face_track_offset_frames':0,'output_start_frame':0,'output_end_frame':25,
        'face_track_source':str(tmp_path/'original.mp4'),'seed':42,'preserve_texture':True,'num_inference_steps':40})
    data=json.loads(calls[0][0].data)
    assert data['face_track_identity']==0 and data['output_end_frame']==25
    assert 'preserve_texture' not in data and 'num_inference_steps' not in data
    assert calls[0][1]['timeout']==settings.tbdub_timeout_seconds


def test_tbdub_rejects_legacy_sampling_controls():
    response=TestClient(app).post('/jobs',data={'target_language':'es','mode':'quality','latentsync_steps':'40'},files={'video':('clip.mp4',b'test')})
    assert response.status_code==400 and 'two-step' in response.text


def test_explicit_quality_voice_and_style_are_persisted():
    response=TestClient(app).post('/jobs',data={'target_language':'es','mode':'quality','tts_backend':'cosyvoice3','options_json':json.dumps({'speech_style':'conversational'})},files={'video':('clip.mp4',b'test')})
    assert response.status_code==201,response.text
    state=o.get_job(response.json()['job_id'])
    assert state.tts_backend=='cosyvoice3' and state.options['speech_style']=='conversational'
    assert state.options['translation_profile']=='quality'
