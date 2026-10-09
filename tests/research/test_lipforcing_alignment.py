import importlib.util
from pathlib import Path
import pytest
torch=pytest.importorskip('torch')
ROOT=Path(__file__).resolve().parents[2]/'experiments/translation_quality'
def load(name):
    spec=importlib.util.spec_from_file_location(name,ROOT/(name+'.py'));m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
alignment=load('lipforcing_alignment');adapter=load('lipforcing_cuda')


def test_conditioning_grid_never_truncates_or_exports_padding():
    for n in range(1,501):
        latent,padded=adapter.generation_grid(n)
        assert latent%3==0 and padded==1+4*(latent-1) and n<=padded<n+12
    with pytest.raises(ValueError):adapter.generation_grid(0)


def test_reference_alignment_and_inverse_for_rotated_translated_landmarks():
    target=torch.tensor([[17.,20.],[58.,20.],[37.5,40.]])*5.6
    rotation=torch.tensor([[.8,-.6],[.6,.8]])
    points=(target@rotation.T*1.2+torch.tensor([120.,90.]))[None]
    matrix=alignment.matrices(points,[30,20,900])
    local=points-torch.tensor([30,20])
    mapped=local@matrix[:,:,:2].transpose(1,2)+matrix[:,:,2][:,None]
    expected=(target+.5)*torch.tensor([512/420,512/560])-.5
    assert torch.allclose(mapped[0],expected,atol=1e-4)
    back=alignment.inverse(matrix)
    restored=mapped@back[:,:,:2].transpose(1,2)+back[:,:,2][:,None]
    assert torch.allclose(restored,local,atol=1e-4)


def test_restore_preserves_source_outside_mask_without_rgb_averaging():
    source=torch.full((1,3,96,96),70,dtype=torch.uint8)
    generated=torch.full((1,3,64,64),190,dtype=torch.uint8)
    alpha=torch.zeros(1,1,64,64);alpha[:,:,24:40,24:40]=1
    matrix=torch.tensor([[[1.,0,0],[0,1,0]]])
    out=alignment.restore(source,generated,alpha,alpha>0,matrix,[16,16,64])
    assert out[0,:,48,48].eq(190).all()
    assert torch.equal(out[:,:,:16],source[:,:,:16])
    assert out[0,:,20,20].eq(70).all()
