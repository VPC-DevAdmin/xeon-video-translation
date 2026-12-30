"""Serving geometry and color parity, independent of model weights and CUDA."""
import importlib.util
from pathlib import Path
import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[2]/'services/lipsync-tbdub/app'

def module(name):
    spec=importlib.util.spec_from_file_location(name,ROOT/f'{name}.py')
    result=importlib.util.module_from_spec(spec);spec.loader.exec_module(result);return result

geometry=module('geometry')
tensors=module('tensors')


def track():
    return {'fps':25,'frames':100,'people':[{'id':0,'presence':1},{'id':1,'presence':1}],
        'landmarks':[np.tile([[150,150],[210,150],[180,195]],(100,1,1)).tolist(),np.tile([[700,150],[760,150],[730,195]],(100,1,1)).tolist()],
        'visible':[[1]*100,[1]*100]}


def test_tracks_choose_only_the_requested_presenter():
    roi,identity,presence=geometry.select_roi(track(),0,10,50,1000,600)
    assert identity==0 and presence==1
    x,y,s=roi
    assert x<180<x+s and y<195<y+s and x+s<700
    assert geometry.select_roi(track(),1,0,80,1000,600)[1]==1


def test_multiple_faces_without_assignment_fail_closed():
    with pytest.raises(ValueError,match='Select a speaker'): geometry.select_roi(track(),None,0,10,1000,600)


@pytest.mark.parametrize('offset,count',[(95,10),(-1,10),(0,0)])
def test_incomplete_track_rejected(offset,count):
    with pytest.raises(ValueError): geometry.select_roi(track(),0,offset,count,1000,600)


def test_missing_and_overlapping_faces_fail_closed():
    t=track();t['visible'][0]=[0]*100
    with pytest.raises(ValueError,match='reliably visible'):geometry.select_roi(t,0,0,50,1000,600)
    t=track();t['landmarks'][1]=t['landmarks'][0]
    with pytest.raises(ValueError,match='another presenter'):geometry.select_roi(t,0,0,50,1000,600)


def test_gpu_color_math_matches_upstream_skimage():
    torch=pytest.importorskip('torch')
    color=pytest.importorskip('skimage.color')
    rng=np.random.default_rng(42)
    ref=rng.random((3,24,32,3));gen=rng.random((3,24,32,3))*.7+.15
    g=torch.from_numpy(gen).permute(0,3,1,2)
    r=torch.from_numpy(ref).permute(0,3,1,2)
    gpu=tensors.match_color(g,r).permute(0,2,3,1).numpy()
    expected=[]
    for a,b in zip(gen,ref):
        gl,rl=color.rgb2lab(a),color.rgb2lab(b)
        corrected=(gl-gl.mean((0,1)))*rl.std((0,1))/gl.std((0,1))+rl.mean((0,1))
        expected.append(color.lab2rgb(corrected))
    assert np.max(np.abs(gpu-np.array(expected)))<2e-5


def test_constant_color_and_source_outside_crop_preserved():
    torch=pytest.importorskip('torch')
    fixed=torch.ones(2,3,32,32)*.4
    assert torch.isfinite(tensors.match_color(fixed,fixed)).all()
    source=torch.randint(0,255,(2,3,100,150),dtype=torch.uint8)
    generated=torch.ones(2,3,32,32)*200
    output=tensors.composite(source,generated,[30,20,60],feather=12)
    assert torch.equal(source[:,:,:20],output[:,:,:20])
    assert torch.equal(source[:,:,:,90:],output[:,:,:,90:])
    assert torch.equal(source[:,:,20,30:90],output[:,:,20,30:90])
    assert output[:,:,50,60].eq(200).all()


def test_moving_presenter_near_camera_edge_remains_inside_actual_blend_border():
    t=track();pts=np.array(t['landmarks'][1])
    pts[:50]+=np.array([200,0]);t['landmarks'][1]=pts.tolist()
    roi,identity,presence=geometry.select_roi(t,1,0,100,1000,600)
    assert identity==1 and roi[0]+roi[2]==1000 and presence==1
    assert (pts[...,0] < roi[0]+roi[2]-32).all()


def test_face_inside_actual_blend_border_is_still_rejected():
    t=track();pts=np.array(t['landmarks'][1]);pts+=np.array([230,0]);t['landmarks'][1]=pts.tolist()
    with pytest.raises(ValueError,match='crop border'):geometry.select_roi(t,1,0,100,1000,600)


@pytest.mark.parametrize('dtype_name',['float32','bfloat16'])
def test_batched_cuda_normalization_matches_upstream_per_image_conversion(dtype_name):
    torch=pytest.importorskip('torch')
    dtype=getattr(torch,dtype_name)
    video=torch.randint(0,256,(77,3,16,16),dtype=torch.uint8)
    batched=tensors.preprocess_video(video,dtype,'cpu')
    original=torch.stack([(frame.float().to(dtype)*(2/255)-1).unsqueeze(0) for frame in video],dim=2)
    assert torch.equal(batched,original)


def test_one_cfr_endpoint_frame_can_repeat_the_last_visible_track():
    t=track()
    assert geometry.select_roi(t,1,95,6,1000,600)[1]==1
    with pytest.raises(ValueError,match='complete render window'):geometry.select_roi(t,1,95,7,1000,600)
    t['visible'][1][-1]=0
    with pytest.raises(ValueError,match='reliably visible'):geometry.select_roi(t,1,100,1,1000,600)


def test_settling_tail_keeps_other_presenter_body_and_single_mouth_pixels():
    torch=pytest.importorskip('torch')
    source=torch.randint(0,256,(3,3,100,150),dtype=torch.uint8)
    patch=torch.randint(0,256,source.shape,dtype=torch.uint8)
    result=tensors.copy_face_patch(source,patch,[90,10,40])
    # Outside the square the other presenter is untouched.
    outside=torch.ones(100,150,dtype=torch.bool);outside[10:50,90:130]=False
    assert torch.equal(result[:,:,outside],source[:,:,outside])
    # Past the 10-pixel soft edge the mouth is the patch alone, not a mixture of two mouths.
    assert torch.equal(result[:,:,19:41,99:121],patch[:,:,19:41,99:121])
    # The edge itself lies between the two pictures, so the square's outline does not show.
    low=torch.minimum(source,patch)[:,:,10:50,90:130];high=torch.maximum(source,patch)[:,:,10:50,90:130]
    assert bool(((result[:,:,10:50,90:130]>=low)&(result[:,:,10:50,90:130]<=high)).all())
    with pytest.raises(ValueError,match='outside'):
        tensors.copy_face_patch(source,patch,[150,10,40])   # wholly off the picture; a square that overlaps it is clipped
    with pytest.raises(ValueError,match='matching'):
        tensors.copy_face_patch(source,patch[:1],[90,10,40])
