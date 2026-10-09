import importlib.util
from pathlib import Path

import pytest
torch=pytest.importorskip('torch')

ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('tbdub_composite',ROOT/'experiments/translation_quality/tbdub_composite.py')
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_other_presenter_and_outer_border_remain_source():
    source=torch.full((2,3,120,200),17,dtype=torch.uint8)
    generated=torch.full((2,3,64,64),220,dtype=torch.uint8)
    result=module.composite_crop_tensor(source,generated,[110,20,64],feather=8)
    assert torch.equal(source[:,:,:,:110],result[:,:,:,:110])
    assert torch.equal(source[:,:,:20,:],result[:,:,:20,:])
    assert torch.equal(source[:,:,84:,:],result[:,:,84:,:])
    assert torch.equal(source[:,:,:,174:],result[:,:,:,174:])
    assert (result[:,:,20,110:174]==17).all()
    assert (result[:,:,40:64,130:154]==220).all()
    assert (source==17).all()  # decoder surfaces are not modified


def test_frame_change_is_preserved_without_ghosting():
    source=torch.zeros((2,3,80,80),dtype=torch.uint8)
    generated=torch.stack([torch.full((3,64,64),10),torch.full((3,64,64),240)]).byte()
    result=module.composite_crop_tensor(source,generated,[8,8,64],feather=8)
    assert (result[0,:,30:40,30:40]==10).all()
    assert (result[1,:,30:40,30:40]==240).all()


@pytest.mark.parametrize('roi', [[50,10,64],[-1,10,64],[10,50,64]])
def test_outside_roi_rejected(roi):
    with pytest.raises(ValueError):
        module.composite_crop_tensor(torch.zeros(1,3,80,80),torch.zeros(1,3,64,64),roi)
