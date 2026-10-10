import importlib
from pathlib import Path
import sys
import types
import pytest

torch=pytest.importorskip('torch')
ROOT=Path(__file__).resolve().parents[2]
package=types.ModuleType('detail_tensor_app');package.__path__=[str(ROOT/'services/lipsync-tbdub/app')]
sys.modules['detail_tensor_app']=package
detail=importlib.import_module('detail_tensor_app.detail')
audit=importlib.import_module('detail_tensor_app.detail_audit')


def inputs():
    torch.manual_seed(12)
    source=torch.randint(118,138,(2,3,64,64),dtype=torch.uint8)
    generated=torch.full_like(source,128)
    labels=torch.full((2,64,64),17,dtype=torch.uint8)
    labels[:,20:25,26:38]=12
    flow=torch.zeros(2,2,64,64)
    return source,generated,labels,labels.clone(),flow,flow.clone()


def test_zero_strength_exact_and_no_temporal_mouth_or_lower_face_transfer():
    values=inputs();assert torch.equal(detail.transfer(*values,0)[0],values[1])
    output,row=detail.transfer(*values,.5)
    assert row['changed_pixels']>0 and row['protected_pixels_changed']==0
    assert torch.equal(output[:,:,35:],values[1][:,:,35:])
    assert torch.equal(output[:,:,18:27,24:40],values[1][:,:,18:27,24:40])
    # Changing another frame cannot influence this frame.
    values[0][1]=0
    isolated,_=detail.transfer(*values,.5)
    assert torch.equal(output[0],isolated[0])


def test_bad_alignment_segmentation_or_lighting_keeps_generated_pixels():
    values=inputs();values[4][:]=100
    assert torch.equal(detail.transfer(*values)[0],values[1])
    values=inputs();values[3][:]=1
    assert torch.equal(detail.transfer(*values)[0],values[1])
    values=inputs();values[0][:]=0
    assert torch.equal(detail.transfer(*values)[0],values[1])


def test_no_face_detail_is_a_reported_noop_and_cpu_wrapper_is_forbidden():
    values=inputs();values[2][:]=0;values[3][:]=0
    output,row=detail.transfer(*values)
    assert row['eligible_pixels']==0 and torch.equal(output,values[1])
    with pytest.raises(RuntimeError,match='CUDA'):detail.preserve(*values[:4],.35)


def test_resize_loss_is_measured_and_constant_regions_remain_unassessed():
    source,generated,labels,*_=inputs()
    report=audit.region_metrics(source,source,labels)
    assert report['hair']['texture_ratio']==pytest.approx(1) and report['hair']['mae']==0
    report=audit.region_metrics(source,generated,labels)
    assert report['hair']['texture_ratio']==0
    flat=audit.region_metrics(generated,generated,labels)
    assert not flat['hair']['assessed'] and flat['hair']['texture_ratio'] is None
    assert not flat['eyes_brows']['assessed']


def test_nonfinite_flow_is_rejected():
    values=inputs();values[4][0,0,0,0]=float('nan')
    with pytest.raises(ValueError,match='Nonfinite'):detail.transfer(*values)


def test_frozen_color_fit_composition_preserves_baseline_mouth():
    from detail_tensor_app.engine import Engine
    from detail_tensor_app.tensors import match_color
    engine=Engine.__new__(Engine)
    torch.manual_seed(7)
    source=torch.randint(0,256,(2,3,128,160),dtype=torch.uint8)
    crops=source[:,:,16:112,32:128]
    generated=torch.randint(0,256,crops.shape,dtype=torch.uint8)
    baseline=engine._composite_batch(source,generated,crops,[32,16,96],0,2,None,None)
    corrected=(match_color(generated.float()/255,crops.float()/255)*255).byte()
    frozen=engine._composite_batch(source,corrected,crops,[32,16,96],0,2,None,{'already_matched':True})
    assert torch.equal(baseline,frozen)
