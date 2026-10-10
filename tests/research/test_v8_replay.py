import copy
import json
from pathlib import Path
import sys
import time

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.detail_candidates import v8_replay, run
from experiments.detail_candidates.plan import digest


@pytest.fixture
def manifest(tmp_path):
    source = tmp_path / 'input.mp4'
    audio = tmp_path / 'speech.wav'
    source.write_bytes(b'accepted source')
    audio.write_bytes(b'accepted waveform')
    expected = {'source_revision': run.TBDUB_SOURCE, 'checkpoint_sha256': run.TBDUB_CHECKPOINT,
                'seed': 42, 'generated_sha256': 'a' * 64, 'frame_rois': [[4, 6, 80]] * 25,
                'frames': 25, 'input_frames': 25, 'output_start_frame': 0, 'output_end_frame': 25,
                'face_identity': 0, 'crop_mode': 'tracked', 'color_mode': 'stable_skin',
                'matte_stabilization': True, 'motion_context': None}
    payload = {'video_path': str(source), 'audio_path': str(audio), 'face_track_source': str(source),
               'face_track_identity': 0, 'face_track_offset_frames': 100, 'output_start_frame': 0,
               'output_end_frame': 25, 'crop_mode': 'tracked', 'color_mode': 'stable_skin',
               'stabilize_matte': True}
    return {'jobs_root': str(tmp_path), 'tracking_source_sha256': digest(source), 'cases': [
        {'id': 'turn', 'payload': payload, 'expected': expected,
         'detail_audit': {'video_path': str(source), 'start_frame': 0, 'roi': [4, 6, 80], 'frames': 17}}]}


def test_fixed_seed_and_input_sealing(manifest, tmp_path):
    plan = v8_replay.seal(manifest, tmp_path / 'results')
    assert [v['controls'] for v in plan['variants']] == [
        {'seed': 42, 'source_detail_strength': x} for x in (0, .35, .5)]
    assert plan['cases'][0]['sha256']['audio_path'] == digest(manifest['cases'][0]['payload']['audio_path'])
    Path(manifest['cases'][0]['payload']['face_track_source']).write_bytes(b'different tracking source')
    with pytest.raises(ValueError, match='Tracking source'):
        v8_replay.seal(manifest, tmp_path / 'results')


@pytest.mark.parametrize('key,value', [('generated_sha256', 'b' * 64), ('frame_rois', [[6, 6, 80]] * 25),
                                      ('output_start_frame', 1), ('color_mode', 'baseline')])
def test_accepted_replay_requires_pixels_crops_and_controls(manifest, key, value):
    reference = manifest['cases'][0]['expected']
    row = {'status': 'complete', 'report': copy.deepcopy(reference)}
    row['report'][key] = value
    with pytest.raises(ValueError, match=key):
        v8_replay.baseline_matches(row, reference)


def mocks(monkeypatch, manifest):
    calls = []
    monkeypatch.setattr(run, 'workers_valid', lambda *args: None)
    monkeypatch.setattr(v8_replay.review, 'render', lambda *args: None)
    def render(worker, case, variant, plan, out):
        calls.append(variant['id'])
        return {'case': case['id'], 'variant': variant['id'], 'status': 'complete',
                'report': copy.deepcopy(manifest['cases'][0]['expected'])}
    monkeypatch.setattr(run, 'execute', render)
    audit = {'policy': 'source-detail-ablation-v1', 'device': 'cuda', 'cpu_offload': False,
             'source_sha256': digest(manifest['cases'][0]['payload']['video_path']),
             'source_revision': run.TBDUB_SOURCE, 'checkpoint_sha256': run.TBDUB_CHECKPOINT}
    monkeypatch.setattr(run, 'request', lambda *args, **kwargs: audit)
    return calls, audit


def dispatch(manifest, tmp_path):
    return v8_replay.execute(manifest, {'url': 'http://trial', 'gpu_index': 7, 'gpu_uuid': 'GPU-7'},
        {'captured_unix': time.time(), 'gpus': {'2': 'GPU-reserved', '7': 'GPU-7'}}, tmp_path / 'results')


def test_failed_parity_stops_all_detail_candidates(manifest, tmp_path, monkeypatch):
    calls, _ = mocks(monkeypatch, manifest)
    manifest['cases'][0]['expected']['generated_sha256'] = 'b' * 64
    def mismatch(*args):
        calls.append('baseline')
        row = copy.deepcopy(manifest['cases'][0]['expected'])
        row['generated_sha256'] = 'a' * 64
        return {'case': 'turn', 'variant': 'baseline', 'status': 'complete', 'report': row}
    monkeypatch.setattr(run, 'execute', mismatch)
    with pytest.raises(ValueError, match='baseline parity'):
        dispatch(manifest, tmp_path)
    assert calls == ['baseline']
    state = json.loads((tmp_path / 'results/results.json').read_text())
    assert state['status'] == 'failed' and state['baseline_parity_passed'] is False
    assert state['production_defaults_changed'] is False


def test_audit_cuda_provenance_required_before_candidates(manifest, tmp_path, monkeypatch):
    calls, audit = mocks(monkeypatch, manifest)
    audit['device'] = 'cpu'
    with pytest.raises(ValueError, match='CUDA source ablation'):
        dispatch(manifest, tmp_path)
    assert calls == ['baseline']


def test_every_baseline_precedes_any_detail_candidate(manifest, tmp_path, monkeypatch):
    calls, _ = mocks(monkeypatch, manifest)
    other = copy.deepcopy(manifest['cases'][0]); other['id'] = 'second'
    manifest['cases'].append(other)
    # The real renderer creates the parent case directory for its outputs.
    original = run.execute
    def render(worker, case, variant, plan, out):
        (out / case['id']).mkdir(exist_ok=True)
        return original(worker, case, variant, plan, out)
    monkeypatch.setattr(run, 'execute', render)
    state = dispatch(manifest, tmp_path)
    assert calls == ['baseline', 'baseline', 'detail-035', 'detail-050', 'detail-035', 'detail-050']
    assert state['status'] == 'complete' and state['baseline_parity_passed'] is True
    assert state['quality_floor_passed'] is None
