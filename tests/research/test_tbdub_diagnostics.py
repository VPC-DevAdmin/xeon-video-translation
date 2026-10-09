import importlib.util
from pathlib import Path
import pytest
torch=pytest.importorskip('torch')
root=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('tbdub_diagnostics',root/'services/lipsync-tbdub/app/diagnostics.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


def test_unchanged_texture_and_identity_proxies_do_not_flag():
    torch.manual_seed(1)
    original=torch.randint(0,256,(4,3,128,128),dtype=torch.uint8)
    report=module.appearance_audit(original,original,1,4)
    assert report['chin_texture_review_frames']==report['upper_face_review_frames']==[]
    assert report['chin_texture_ratio_median']==pytest.approx(1.)
    assert not report['perceptual_rating'] and not report['learned_identity_check']


def test_lost_chin_texture_and_changed_upper_face_are_exposed():
    torch.manual_seed(1)
    original=torch.randint(0,256,(4,3,128,128),dtype=torch.uint8)
    generated=original.clone()
    generated[2,:,-26:-5,:]=128
    generated[3,:,:51]=0
    report=module.appearance_audit(generated,original,1,4)
    assert 2 in report['chin_texture_review_frames']
    assert 3 in report['upper_face_review_frames']


def test_source_hand_or_head_motion_is_not_replaced_by_temporal_check():
    original=torch.stack([torch.full((3,128,128),v,dtype=torch.uint8) for v in [0,10,100,240]])
    assert module.temporal_audit(original,original)['review_frames']==[]


def test_segmented_texture_proxy_measures_face_instead_of_shirt():
    import sys,types
    package=types.ModuleType('diagnostic_app');package.__path__=[str(root/'services/lipsync-tbdub/app')]
    sys.modules['diagnostic_app']=package;module.__package__='diagnostic_app'
    torch.manual_seed(3)
    source=torch.randint(0,256,(2,3,128,128),dtype=torch.uint8)
    labels=torch.zeros(2,128,128,dtype=torch.uint8)
    labels[:,20:92,25:105]=1;labels[:,50:56,50:80]=12
    shirt=source.clone();shirt[:,:,-25:]=128
    report=module.appearance_audit(shirt,source,0,2,source_labels=labels)
    assert report['chin_texture_review_frames']==[] and report['chin_texture_assessed']
    blurred=source.clone();blurred[:,:,32:94,25:105]=128
    report=module.appearance_audit(blurred,source,0,2,source_labels=labels)
    assert report['chin_texture_review_frames']==[0,1]
    missing=module.appearance_audit(source,source,0,2,source_labels=torch.zeros_like(labels))
    assert not missing['chin_texture_assessed'] and missing['chin_texture_review_frames']==[]


def test_separable_mask_dilation_matches_square_including_edges():
    spec=importlib.util.spec_from_file_location('pooling',root/'services/lipsync-tbdub/app/pooling.py')
    pooling=importlib.util.module_from_spec(spec);spec.loader.exec_module(pooling);dilate=pooling.dilate
    import torch.nn.functional as F
    torch.manual_seed(8);value=torch.randn(2,1,32,48)
    for kernel in (1,17,33,65,101):
        assert torch.equal(dilate(value,kernel),F.max_pool2d(value,kernel,1,kernel//2))
