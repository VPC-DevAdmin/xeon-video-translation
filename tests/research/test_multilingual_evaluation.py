import importlib.util
import json
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[2]


def module(path):
    spec = importlib.util.spec_from_file_location('isolated_module', ROOT / path)
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


def test_production_defaults_and_explicit_opt_in(monkeypatch):
    monkeypatch.delenv('MOSS_EXPERIMENTAL_LANGUAGES', raising=False)
    languages = module('services/tts-moss/app/languages.py')
    assert set(languages.LANGUAGES) == {'en', 'es'}
    assert languages.enabled_languages('fr,ja,hi,fr')['hi'] == 'Hindi'
    with pytest.raises(ValueError):
        languages.enabled_languages('xx')


def test_hindi_can_be_recognized_without_claiming_word_alignment(monkeypatch):
    qc = module('services/speech-qc/app/languages.py')
    monkeypatch.delenv('SPEECH_QC_EXPERIMENTAL_LANGUAGES', raising=False)
    with pytest.raises(ValueError):
        qc.language_config('hi')
    monkeypatch.setenv('SPEECH_QC_EXPERIMENTAL_LANGUAGES', 'hi,ja,zh,ko')
    assert qc.language_config('hi') == ('Hindi', False)
    assert qc.language_config('ja') == ('Japanese', True)
    assert qc.language_config('zh') == ('Chinese', True)
    assert qc.language_config('ko') == ('Korean', True)
    for code in ('gu','ta','pa'):
        with pytest.raises(ValueError): qc.language_config(code)


def test_script_aware_comparison_and_trial_coverage():
    evaluate = module('scripts/evaluate_languages.py')
    assert evaluate.character_error_rate('什么是模型？', '什么是模型') == 0
    assert evaluate.character_error_rate('モデルとは何ですか？', 'モデルとは何ですか') == 0
    assert evaluate.normalized('है') != evaluate.normalized('ह')
    assert evaluate.character_error_rate('bonjour', 'bonsoir') > 0
    manifest = json.loads((ROOT / 'experiments/multilingual/cases.json').read_text())
    evaluate.validate_manifest(manifest)
    trials = list(evaluate.trials(manifest, Path('/jobs/test')))
    assert len(trials) == 35
    assert all({c['speaker'] for _, c, req in trials if req['language'] == lang} == {'S0', 'S1'}
               for lang in manifest['languages'])
    assert all(req.get('target_seconds') is None for _, c, req in trials if c['id'] == 'chris-intro')
    manifest['cases'][0]['texts'].pop('hi')
    with pytest.raises(ValueError):
        evaluate.validate_manifest(manifest)


def test_corrupt_audio_or_unapproved_model_cannot_be_reused(tmp_path):
    evaluate = module('scripts/evaluate_languages.py')
    audio = tmp_path / 'take.wav'
    audio.write_bytes(b'fixture')
    report = dict(policy='moss-tts-v1.5-cuda-v1',model_revision=evaluate.MODEL_REVISION,
        codec_revision=evaluate.CODEC_REVISION,cpu_offload=False,reference_sha256='reference',
        devices={'language_model':'cuda','codec_encoder':'cuda','codec_decoder':'cuda'},
        sha256=evaluate.digest(audio))
    evaluate.verified_synthesis(report, audio, 'reference')
    for key, value in [('model_revision','other'), ('cpu_offload',True), ('reference_sha256','wrong')]:
        with pytest.raises(ValueError):
            evaluate.verified_synthesis({**report,key:value}, audio, 'reference')
    audio.write_bytes(b'changed')
    with pytest.raises(ValueError):
        evaluate.verified_synthesis(report, audio, 'reference')


@pytest.mark.parametrize('experimental', [False, True])
def test_http_service_rejects_unenabled_languages_and_accepts_isolated_trials(tmp_path, monkeypatch, experimental):
    import importlib
    import sys
    import types
    from fastapi.testclient import TestClient
    name = 'moss_http_experimental' if experimental else 'moss_http_default'
    package = types.ModuleType(name)
    package.__path__ = [str(ROOT/'services/tts-moss/app')]
    monkeypatch.setitem(sys.modules, name, package)
    monkeypatch.setenv('MOSS_EXPERIMENTAL_LANGUAGES', 'fr,de,pt,ja,zh,hi,ko' if experimental else '')
    monkeypatch.setenv('JOB_ARTIFACTS_DIR', str(tmp_path))
    service = importlib.import_module(name+'.main')

    class FakeCUDA:
        gpu = 'test CUDA service'
        def audit(self): return {'language_model':'cuda','codec_encoder':'cuda','codec_decoder':'cuda'}
        def render(self, request): return {'language':request.language,'text':request.text}

    monkeypatch.setattr(service, '_engine', FakeCUDA())
    reference = tmp_path/'reference.wav'
    reference.write_bytes(b'fixture')
    client = TestClient(service.app)
    for language in ['es','fr','de','pt','ja','zh','hi','ko']:
        response = client.post('/synthesize', json=dict(language=language,text='Spoken text',
            reference_path=str(reference),output_path=str(tmp_path/'output.wav')))
        assert response.status_code == (200 if experimental or language == 'es' else 422)
    assert set(client.get('/ready').json()['experimental_languages']) == ({'fr','de','pt','ja','zh','hi','ko'} if experimental else set())
    for language in ('gu','ta','pa'):
        response = client.post('/synthesize',json=dict(language=language,text='Spoken text',
            reference_path=str(reference),output_path=str(tmp_path/'output.wav')))
        assert response.status_code==422
    # Explicit language opt-in never broadens the shared-volume path boundary.
    response = client.post('/synthesize', json=dict(language='es',text='Spoken text',
        reference_path=str(reference),output_path='/outside-jobs/output.wav'))
    assert response.status_code == 400
    for loaded_name in list(sys.modules):
        if loaded_name.startswith(name+'.'):
            monkeypatch.delitem(sys.modules, loaded_name)


def test_review_escapes_transcripts_and_keeps_languages_separate(tmp_path):
    review = module('scripts/build_language_review.py')
    (tmp_path/'manifest.json').write_text(json.dumps({'languages':{'es':'Spanish','hi':'Hindi'}}))
    row = dict(language='es',request={'output_path':'/jobs/es-chris-intro-natural.wav','text':'<script>alert(1)</script>'},
        source_start=1,source_end=3,synthesis={'report':{'audio_seconds':2}},
        recognition={'text':'<img src=x onerror=alert(1)>','alignment_available':True})
    (tmp_path/'es.evaluation.json').write_text(json.dumps(row))
    review.build(tmp_path)
    html = (tmp_path/'review.html').read_text()
    assert '<script>alert(1)</script>' not in html
    assert '&lt;script&gt;alert(1)&lt;/script&gt;' in html
    assert '<img src=x' not in html
    assert 'id="es"' in html and 'id="hi"' in html
    assert 'data-language="es"' in html and 'data-language="hi"' in html
