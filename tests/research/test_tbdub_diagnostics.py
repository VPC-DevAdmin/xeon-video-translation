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
