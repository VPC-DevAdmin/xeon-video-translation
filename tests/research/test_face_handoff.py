import importlib
import sys
import types
from pathlib import Path
import pytest
torch=pytest.importorskip('torch')
ROOT=Path(__file__).resolve().parents[2]/'services/lipsync-tbdub/app'

@pytest.fixture
def module(monkeypatch):
    package=types.ModuleType('handoff_test');package.__path__=[str(ROOT)]
    monkeypatch.setitem(sys.modules,'handoff_test',package)
    return importlib.import_module('handoff_test.handoff')


def test_aligned_morph_has_one_moving_feature_and_exact_endpoints(module):
    source=torch.zeros(3,3,64,64,dtype=torch.uint8);source[:,:,:,20:23]=255
    patch=torch.zeros_like(source);patch[:,:,:,28:31]=255
    f=torch.zeros(3,2,64,64);f[:,0]=8;back=-f
    result=module.morph(source,patch,f,back,torch.tensor([0.,.5,1.]))
    assert torch.equal(result[0],patch[0]) and torch.equal(result[-1],source[-1])
    assert torch.equal(result[1,:,:,24:27],source[1,:,:,20:23])
    assert result[1,:,:,:24].eq(0).all() and result[1,:,:,27:].eq(0).all()
    assert source[:,:,:,20:23].eq(255).all()


def test_split_patches_use_global_tail_progress(module):
    whole=module.progress(torch.arange(9),9)
    chunks=torch.cat([module.progress(torch.arange(4),9),module.progress(torch.arange(4,9),9)])
    assert torch.equal(chunks,whole) and whole[0]==0 and whole[-1]==1
    with pytest.raises(ValueError):module.progress(torch.arange(1),1)


def test_morph_rejects_invalid_flow_and_progress(module):
    a=torch.zeros(1,3,64,64,dtype=torch.uint8);f=torch.zeros(1,2,64,64)
    for bad in (torch.tensor([-1.]),torch.tensor([float('nan')]),torch.tensor([2.])):
        with pytest.raises(ValueError):module.morph(a,a,f,f,bad)
    with pytest.raises(ValueError):module.morph(a,a,f[:,:,:32],f,torch.tensor([.5]))


def test_source_relative_texture_pop_is_detected_without_flagging_source_change(module):
    diagnostics=importlib.import_module('handoff_test.diagnostics')
    import torch.nn.functional as F
    torch.manual_seed(10)
    source=torch.randint(35,220,(1,3,128,128),dtype=torch.uint8).repeat(6,1,1,1)
    labels=torch.ones(6,128,128,dtype=torch.uint8);labels[:,95:101,56:73]=12
    blur=F.avg_pool2d(source.float(),3,1,1).round().byte()
    changed=blur.clone();changed[3:]=source[3:]
    report=diagnostics.appearance_transition_audit(changed,source,labels)
    assert 3 in report['review_frames']
    assert diagnostics.appearance_transition_audit(changed,changed,labels)['review_frames']==[]
    missing=diagnostics.appearance_transition_audit(changed,source,torch.zeros_like(labels))
    assert not any(missing['assessed_frames']) and missing['review_frames']==[]
    closed=labels.clone();closed[closed==12]=1;closed[:,70:84,57:71]=10
    assert 3 in diagnostics.appearance_transition_audit(changed,source,closed)['review_frames']
    assert diagnostics.appearance_transition_audit(source,source,closed)['review_frames']==[]


def test_cached_geometry_is_content_addressed_and_preserves_api_rounding(module,tmp_path):
    import numpy as np,json,hashlib
    cache=importlib.import_module('handoff_test.track_cache')
    source='a'*64;key=hashlib.sha256(f'{source}|{cache.VERSION}|fps=25|smooth=5'.encode()).hexdigest()
    folder=tmp_path/'cache/latentsync_identities';folder.mkdir(parents=True)
    path=folder/(key+'.npz')
    values=dict(version=np.array(cache.VERSION),count=np.array(1),frames=np.array(2),
        meta=np.array(json.dumps({'presence':[1.],'centers':[[10.12,20.25]]})),
        landmarks_0=np.full((2,3,2),12.34567),visible_0=np.ones(2),mouth_0=np.array([.123456,np.nan]))
    np.savez(path,**values)
    result=cache.read(tmp_path,source)
    assert result['landmarks'][0][0][0]==[12.346,12.346]
    assert result['mouth'][0]==[.1235,None]
    assert result['geometry_cache']['inference_skipped']
    assert cache.read(tmp_path,'b'*64) is None
    assert cache.read(tmp_path,source,smooth=7) is None
    values['landmarks_0']=np.full((2,3,2),np.nan);np.savez(path,**values)
    assert cache.read(tmp_path,source) is None
    path.write_bytes(b'corrupted');assert cache.read(tmp_path,source) is None
