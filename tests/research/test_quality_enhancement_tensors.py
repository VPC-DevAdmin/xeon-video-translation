import importlib.util
from pathlib import Path
import pytest
torch=pytest.importorskip('torch')
ROOT=Path(__file__).resolve().parents[2]/'services/lipsync-tbdub/app'
def load(name):
    spec=importlib.util.spec_from_file_location(name,ROOT/(name+'.py'))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module
tensors=load('tensors');diagnostics=load('learned_diagnostics')


def test_stable_color_preserves_identical_texture():
    torch.manual_seed(2)
    frames=torch.randint(20,220,(5,3,128,128),dtype=torch.uint8)
    parameters=tensors.stable_color_parameters(frames,frames)
    corrected=tensors.apply_color_parameters(frames.float()/255,parameters)
    assert (corrected-frames.float()/255).abs().max()<.0001


def test_tracked_composite_preserves_every_pixel_outside_each_frame_crop():
    source=torch.randint(0,255,(3,3,160,200),dtype=torch.uint8)
    generated=torch.zeros(3,3,64,64,dtype=torch.uint8)
    rois=[[20,20,100],[30,20,100],[40,20,100]]
    output=tensors.composite_tracked(source,generated,rois)
    for i,(x,y,s) in enumerate(rois):
        mask=torch.ones(160,200,dtype=torch.bool);mask[y:y+s,x:x+s]=False
        assert torch.equal(output[i,:,mask],source[i,:,mask])


def test_color_fit_skips_background_and_shirt_without_skin_coverage():
    source=torch.zeros(5,3,128,128,dtype=torch.uint8)
    generated=torch.ones_like(source)*180
    gain,bias=tensors.stable_color_parameters(generated,source)
    assert torch.equal(gain,torch.ones_like(gain)) and torch.equal(bias,torch.zeros_like(bias))


def test_optical_flow_warp_tracks_real_motion():
    image=torch.arange(64).float().reshape(1,1,8,8)
    flow=torch.zeros(1,2,8,8);flow[:,0]=1
    warped,valid=diagnostics.warp(image,flow)
    assert torch.allclose(warped[:,:,:,:-1],image[:,:,:,1:],atol=1e-5)
    assert not valid[:,:,:,-1].any()


def test_cuda_mfcc_equivalent_to_training_frontend():
    psf=pytest.importorskip('python_speech_features')
    torch.manual_seed(4);wave=torch.randn(20017)*.03
    expected=torch.from_numpy(psf.mfcc((wave.double()*32768).numpy(),16000)).T.float()
    actual=diagnostics.mfcc(wave)
    assert actual.shape==expected.shape
    assert torch.allclose(actual,expected,rtol=2e-4,atol=2e-4)
