import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('tbdub_trial', ROOT/'experiments/translation_quality/tbdub_trial.py')
trial = importlib.util.module_from_spec(spec)
spec.loader.exec_module(trial)


def video(**changes):
    stream = dict(codec_type='video', width=1920, height=1080, avg_frame_rate='25/1')
    stream.update(changes)
    return {'streams':[stream], 'format':{'duration':'8.0'}}


def case():
    return dict(source='source.mp4', audio='speech.wav', roi=[1380,100,512])


def probes(monkeypatch, source=None, duration='8.0'):
    monkeypatch.setattr(trial,'probe',lambda path: (source or video()) if path=='source.mp4' else {'format':{'duration':duration}})


def test_complete_eight_second_slot(monkeypatch):
    probes(monkeypatch)
    assert trial.validate_case(case()) == 200


@pytest.mark.parametrize('change', [dict(avg_frame_rate='30000/1001'), dict(side_data_list=[{'rotation':90}]), dict(tags={'rotate':'180'})])
def test_reject_unprepared_timestamps_or_rotation(monkeypatch, change):
    probes(monkeypatch,video(**change))
    with pytest.raises(ValueError): trial.validate_case(case())


@pytest.mark.parametrize('roi', [[1500,100,512],[-1,100,512],[1380,900,512],[1380,100,1],[1380.0,100,512]])
def test_invalid_roi_fails_before_cuda(monkeypatch, roi):
    probes(monkeypatch)
    with pytest.raises(ValueError): trial.validate_case(dict(case(),roi=roi))


@pytest.mark.parametrize('duration', ['8.1','16.04','0.0','9.0'])
def test_no_looping_off_grid_or_unbounded_windows(monkeypatch,duration):
    probes(monkeypatch,duration=duration)
    with pytest.raises(ValueError): trial.validate_case(case())


def test_device_audit_rejects_cpu_neural_component():
    def model(device): return SimpleNamespace(parameters=lambda: iter([SimpleNamespace(device=device)]))
    pipeline=SimpleNamespace(dit=model('cuda:0'),vae=model('cuda:0'),hubert_processor=model('cpu'))
    with pytest.raises(RuntimeError,match='hubert_processor'): trial.device_audit(pipeline)


def test_device_audit_requires_loaded_weights():
    empty=SimpleNamespace(parameters=lambda: iter([]))
    with pytest.raises(RuntimeError): trial.device_audit(SimpleNamespace(dit=empty))


def test_device_audit_accepts_gpu_components():
    model=SimpleNamespace(parameters=lambda: iter([SimpleNamespace(device='cuda:0')]))
    assert set(trial.device_audit(SimpleNamespace(dit=model,vae=model,hubert_processor=model))) == {'dit','vae','hubert_processor'}
