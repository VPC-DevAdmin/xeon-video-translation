"""Reference fixtures produced by Transformers 4.52.1's NumPy frontend."""
import importlib.util
from pathlib import Path
import hashlib
import json
import numpy as np
import pytest
torch=pytest.importorskip('torch')
ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('index_front',ROOT/'services/tts-index/app/frontend.py')
front=importlib.util.module_from_spec(spec);spec.loader.exec_module(front)


@pytest.mark.parametrize('name,tolerance',[('silence',1e-6),('noise',3e-5),('tone',.0051)])
def test_fft_frontend_against_pinned_reference(name,tolerance):
    root=ROOT/'tests/research/fixtures';path=root/('index-seamless-'+name+'.npz')
    metadata=json.loads((root/'index-seamless-provenance.json').read_text())
    assert hashlib.sha256(path.read_bytes()).hexdigest()==metadata['fixtures'][path.name]
    with np.load(path,allow_pickle=False) as fixture:
        values=front.features(torch.from_numpy(fixture['wave'])[None],torch.from_numpy(fixture['window']),torch.from_numpy(fixture['mel_filters']))
        np.testing.assert_allclose(values['input_features'].numpy(),fixture['expected'],rtol=0,atol=tolerance)
        assert values['attention_mask'].shape==values['input_features'].shape[:2]
        assert values['attention_mask'].all()


def test_invalid_and_nonfinite_reference_cannot_enter_model():
    with pytest.raises(ValueError):front.features(torch.zeros(1,200),torch.ones(400),torch.ones(257,80))
    wave=torch.zeros(1,16000);wave[0,10]=float('nan')
    with pytest.raises(ValueError,match='Nonfinite'):front.features(wave,torch.ones(400),torch.ones(257,80))


def test_cpu_reference_frontend_is_forbidden_in_serving():
    original=type('Configuration',(),{'sampling_rate':44100,'stride':2,'num_mel_bins':80})()
    with pytest.raises(RuntimeError,match='configuration'):front.CudaFeatures(original)
