import importlib.util
from pathlib import Path
from types import SimpleNamespace
import pytest

ROOT=Path(__file__).resolve().parents[2]/'services/lipsync-tbdub/app'
spec=importlib.util.spec_from_file_location('conditioning',ROOT/'cache.py')
cache=importlib.util.module_from_spec(spec);spec.loader.exec_module(cache)


def test_gpu_cache_is_bounded_owned_and_content_addressed():
    torch=pytest.importorskip('torch')
    c=cache.ConditioningCache(16)
    a=torch.ones(4)
    c.put(('ref','sha-a',0),a)
    a.zero_()
    first=c.get(('ref','sha-a',0));assert first.eq(1).all()
    first.zero_();assert c.get(('ref','sha-a',0)).eq(1).all()
    c.put(('ref','sha-b',0),torch.ones(4)*2)
    assert c.get(('ref','sha-a',0)) is None
    assert c.get(('ref','sha-b',0)).eq(2).all() and c.bytes==16
    c.put('oversize',torch.ones(100));assert c.bytes==16


def test_reference_cache_never_reuses_generated_motion():
    torch=pytest.importorskip('torch')
    calls=[]
    class WanVideoUnit_ReferenceVideoEmbedder:
        def process(self,pipe,video,latent,*args):
            calls.append('reference');return {'ref_latents':video.clone()}
    class WanVideoUnit_MotionVideoEmbedder:
        def process(self,pipe,video,motion,latent,*args):
            calls.append('source-motion' if motion is None else 'carried-motion')
            motion=video.clone() if motion is None else motion
            latent.copy_(motion);return {'latents':latent,'motion_latents':motion}
    units=[WanVideoUnit_ReferenceVideoEmbedder(),WanVideoUnit_MotionVideoEmbedder()]
    e=SimpleNamespace(pipeline=SimpleNamespace(units=units),conditioning=cache.ConditioningCache(4096),source_key='sha',chunk_index=0)
    cache.install_conditioning_cache(e)
    r=lambda:units[0].process(e.pipeline,torch.ones(3),None,False,(32,32),(16,16))
    r()['ref_latents'].zero_();assert r()['ref_latents'].eq(1).all()
    args=(torch.zeros(3),2,False,(32,32),(16,16))
    units[1].process(e.pipeline,torch.ones(3),None,*args)
    units[1].process(e.pipeline,torch.ones(3),None,*args)
    generated=units[1].process(e.pipeline,None,torch.ones(3)*9,*args)
    assert generated['latents'].eq(9).all()
    assert calls==['reference','source-motion','carried-motion','carried-motion']
    e.source_key='different-bytes';r()
    assert calls[-1]=='reference'
