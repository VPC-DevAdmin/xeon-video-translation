import pytest
import torch
from app.diagnostics import temporal_audit


def test_source_motion_is_not_mislabelled_as_generated_jump():
    source=torch.zeros(8,3,64,64)
    source[4:]=100
    audit=temporal_audit(source,source)
    assert audit['review_frames']==[]
    assert audit['source_max_delta']==audit['generated_max_delta']==100
    assert audit['automatic_selection'] is False


def test_generated_jump_is_flagged_once_inside_exported_core():
    source=torch.zeros(8,3,64,64)
    generated=source.clone();generated[4:]=100
    audit=temporal_audit(generated,source,first=3,last=7)
    assert audit['review_frames']==[4] and audit['first_frame']==3
    assert temporal_audit(generated,source,first=5,last=8)['review_frames']==[]


def test_still_output_cannot_receive_quality_approval():
    source=torch.arange(8).float()[:,None,None,None].expand(-1,3,64,64)
    audit=temporal_audit(source*0,source)
    assert audit['generated_motion_mean']==0 and audit['source_motion_mean']==1
    assert audit['perceptual_rating'] is False


def test_misaligned_crops_are_rejected():
    with pytest.raises(ValueError,match='aligned'):
        temporal_audit(torch.zeros(2,3,64,64),torch.zeros(3,3,64,64))
