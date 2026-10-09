import importlib.util
from pathlib import Path
import pytest
torch=pytest.importorskip('torch')
ROOT=Path(__file__).resolve().parents[2]/'services/lipsync-tbdub/app'
def load(name):
    spec=importlib.util.spec_from_file_location(name,ROOT/(name+'.py'))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module
tensors=load('tensors');diagnostics=load('learned_diagnostics');foreground=load('foreground')


def test_semantic_composite_preserves_colored_background_inside_crop():
    torch.manual_seed(9)
    source=torch.randint(0,255,(2,3,160,200),dtype=torch.uint8)
    labels=torch.zeros((2,128,128),dtype=torch.uint8)
    labels[:,24:104,28:100]=1
    alpha,support=foreground.masks(labels,labels)
    generated=torch.full((2,3,128,128),190,dtype=torch.uint8)
    output=tensors.composite(source,generated,[20,10,128],face_mask=alpha,source_support=support)
    region=output[:,:,10:138,20:148];original=source[:,:,10:138,20:148]
    outside=~support.expand_as(region)
    assert torch.equal(region[outside],original[outside])
    assert output[:,:,70,80].eq(190).all()
    assert torch.equal(source[:,:,:10],output[:,:,:10])


def test_whole_rendered_mouth_and_beard_match_previous_composite():
    labels=torch.ones((2,128,128),dtype=torch.uint8)
    labels[:,70:110]=17  # source beard
    labels[:,70:74,50:70]=12
    generated=labels.clone();generated[:,74:82,48:72]=13
    alpha,support=foreground.masks(labels,generated)
    assert alpha[:,:,72:82,50:70].eq(1).all()
    assert alpha[:,:,96:105,30:90].eq(1).all()
    pixels=torch.stack([torch.full((3,128,128),30),torch.full((3,128,128),220)]).byte()
    source=torch.zeros_like(pixels)
    output=tensors.composite(source,pixels,[0,0,128],face_mask=alpha,source_support=support)
    assert output[0,:,76:80,54:66].eq(30).all()
    assert output[1,:,76:80,54:66].eq(220).all()  # no old mouth blended through
    previous=tensors.composite(source,pixels,[0,0,128])
    assert torch.equal(output[:,:,70:106,30:90],previous[:,:,70:106,30:90])


def test_generated_face_hallucination_cannot_authorize_background_changes():
    source=torch.zeros((2,128,128),dtype=torch.uint8)
    source[:,50:100,50:100]=1
    generated=source.clone()
    generated[:,0:20,0:20]=13
    alpha,support=foreground.masks(source,generated)
    assert alpha[:,:,0:20,0:20].eq(0).all()
    assert not support[:,:,0:20,0:20].any()


def test_tracked_semantic_masks_follow_rois_without_background_leakage():
    source=torch.randint(0,255,(3,3,160,200),dtype=torch.uint8)
    labels=torch.zeros((3,128,128),dtype=torch.uint8);labels[:,24:100,30:100]=1
    alpha,support=foreground.masks(labels,labels)
    generated=torch.full((3,3,128,128),155,dtype=torch.uint8)
    rois=[[20,10,128],[30,10,128],[40,10,128]]
    output=tensors.composite_tracked(source,generated,rois,alpha,support)
    for i,(x,y,size) in enumerate(rois):
        assert torch.equal(output[i,:,y:y+8,x:x+size],source[i,:,y:y+8,x:x+size])
        assert output[i,:,y+60,x+60].eq(155).all()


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
    generated=source.clone()*180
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


def test_profile_mouth_and_segmentation_holes_keep_final_pixel_parity():
    source_labels=torch.zeros((3,128,128),dtype=torch.uint8)
    source_labels[:,25:105,40:95]=1
    source_labels[:,72:105,40:95]=17
    source_labels[:,76:82,44:52]=0  # unreliable original mouth label
    generated_labels=source_labels.clone()
    generated_labels[:,70:85,30:52]=13  # translated profile mouth protrudes
    generated_labels[:,80:86,62:68]=0  # another false interior hole
    alpha,support=foreground.masks(source_labels,generated_labels)
    torch.manual_seed(11)
    source=torch.randint(0,255,(3,3,160,200),dtype=torch.uint8)
    rendered=torch.randint(0,255,(3,3,128,128),dtype=torch.uint8)
    rois=[[20,10,128],[24,10,128],[28,10,128]]
    previous=tensors.composite_tracked(source,rendered,rois)
    corrected=tensors.composite_tracked(source,rendered,rois,alpha,support)
    for i,(x,y,_) in enumerate(rois):
        assert torch.equal(corrected[i,:,y+70:y+85,x+30:x+90],
                           previous[i,:,y+70:y+85,x+30:x+90])
        assert torch.equal(corrected[i,:,y+85:y+100,x+40:x+90],
                           previous[i,:,y+85:y+100,x+40:x+90])
        assert torch.equal(corrected[i,:,y:y+8,x:x+128],source[i,:,y:y+8,x:x+128])
