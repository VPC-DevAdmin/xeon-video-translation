import importlib.util
import json
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('indic_evaluation', ROOT / 'experiments/multilingual/indic_speech.py')
indic = importlib.util.module_from_spec(spec)
spec.loader.exec_module(indic)


def test_duration_does_not_count_utf8_bytes_or_combining_marks():
    assert indic.letter_count('é') == indic.letter_count('e\u0301') == 1
    assert indic.letter_count('હા') == 1
    assert indic.letter_count('மா') == 1
    for text in ('હેલો વિશ્વ', 'வணக்கம் உலகம்', 'ਸਤਿ ਸ੍ਰੀ ਅਕਾਲ'):
        ref, total, seconds = indic.duration_frames(240000, 'reference speech', text, 7.44, True)
        assert ref == 937
        assert total - ref == 698
        assert seconds == 7.44
        assert (total - ref) * 256 / 24000 >= seconds


def test_estimated_duration_keeps_comparison_coverage_and_rejects_overlong_trials():
    ref, total, seconds = indic.duration_frames(240000, 'many reference words', 'hi', 4.82, False)
    assert seconds == 4.82
    assert (total - ref) * 256 / 24000 >= 4.82
    with pytest.raises(ValueError):
        indic.duration_frames(240000, 'hi', 'much longer generated speech', 4.82, False)
    with pytest.raises(ValueError):
        indic.duration_frames(240000, '', 'text', 4.82, True)


def test_snapshot_rejects_corruption_and_wrong_revision(tmp_path):
    asset = tmp_path / 'model.bin'; asset.write_bytes(b'checked fixture')
    manifest = dict(revision='pinned', sha256={'model.bin':indic.digest(asset)})
    (tmp_path / 'download-manifest.json').write_text(json.dumps(manifest))
    assert indic.verify_snapshot(tmp_path, 'pinned') == manifest
    with pytest.raises(ValueError): indic.verify_snapshot(tmp_path, 'other')
    asset.write_bytes(b'changed')
    with pytest.raises(ValueError): indic.verify_snapshot(tmp_path, 'pinned')


def test_language_fixtures_have_separate_backends_and_both_speakers():
    expanded = json.loads((ROOT / 'experiments/multilingual/cases-expansion.json').read_text())
    assert set(expanded['languages']) == {'gu','ko','ta','pa'}
    manifest = json.loads((ROOT / 'experiments/multilingual/cases-indic.json').read_text())
    assert set(manifest['languages']) == indic.LANGUAGES
    assert all(set(c['texts']) == indic.LANGUAGES for c in manifest['cases'])
    assert {c['speaker'] for c in manifest['cases']} == {'S0','S1'}
    assert all(not b['word_alignment'] for b in manifest['language_backends'].values())
    assert expanded['language_backends']['ko']['tts'] == 'moss-v1.5'
    assert all(b['tts'] == 'indicf5' for b in manifest['language_backends'].values())


def test_indic_resume_requires_released_weights_and_cuda(tmp_path):
    path = tmp_path / 'speech.wav'; path.write_bytes(b'audio fixture')
    report = dict(policy=indic.POLICY, model_revision=indic.REVISIONS['indicf5'],
        checkpoint_sha256=indic.CHECKPOINT_SHA, reference_sha256='reference',
        cpu_offload=False, audio_time_stretch=False,
        devices=dict(flow='cuda', mel='cuda', vocoder='cuda', reference_dsp='cuda'),
        sha256=indic.digest(path))
    indic.verified_synthesis(report, path, 'reference')
    for key, value in [('checkpoint_sha256','other'), ('cpu_offload',True), ('audio_time_stretch',True),
                       ('devices',dict(flow='cpu')), ('reference_sha256','wrong')]:
        with pytest.raises(ValueError): indic.verified_synthesis({**report,key:value}, path, 'reference')
    path.write_bytes(b'changed')
    with pytest.raises(ValueError): indic.verified_synthesis(report, path, 'reference')


def test_onnx_allows_shape_bookkeeping_but_rejects_cpu_neural_execution():
    def event(op, provider, inputs, outputs):
        return dict(name=op, args=dict(op_name=op, provider=provider,
            input_type_shape=inputs, output_type_shape=outputs))
    gpu = event('MatMul', 'CUDAExecutionProvider', [{'float':[1,1024]}], [{'float':[1,1024]}])
    shape = event('Shape', 'CPUExecutionProvider', [{'float':[1,1024,900]}], [{'int64':[3]}])
    gather = event('Gather', 'CPUExecutionProvider', [{'int64':[3]}, {'int64':[]}], [{'int64':[]}])
    result = indic.audit_ort_profile([gpu, shape, gather])
    assert result['cpu_neural_operations'] == 0
    assert len(result['cpu_shape_operations']) == 2
    mask = event('Tile','CPUExecutionProvider',[{'bool':[1,1,97]}, {'int64':[3]}],[{'bool':[1,97,97]}])
    assert len(indic.audit_ort_profile([gpu,mask])['cpu_attention_mask_operations']) == 1
    for bad in [event('MatMul','CPUExecutionProvider',[{'float':[1,8]}],[{'float':[1,8]}]),
                event('Gather','CPUExecutionProvider',[{'float':[1,1024]}],[{'int64':[1]}]),
                event('Concat','CPUExecutionProvider',[{'int64':[1000]}],[{'int64':[1000]}]),
                event('Tile','CPUExecutionProvider',[{'float':[1,1,97]}, {'int64':[3]}],[{'float':[1,97,97]}]),
                event('Tile','CPUExecutionProvider',[{'bool':[1,1,1024]}, {'int64':[3]}],[{'bool':[1,1024,1024]}])]:
        with pytest.raises(RuntimeError): indic.audit_ort_profile([gpu,bad])
    with pytest.raises(RuntimeError): indic.audit_ort_profile([shape,gather])
