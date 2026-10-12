"""TAVR FA3 interface adapter: force CUDA flash SDPA, preserving packed boundaries."""
import importlib.machinery
import sys
import types
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


def varlen(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k,
           seqused_q=None, seqused_k=None, softmax_scale=None, causal=False, deterministic=False):
    if seqused_q is not None or seqused_k is not None or causal or deterministic:
        raise ValueError('Unsupported FA3 options')
    if any(t.device.type != 'cuda' for t in (q,k,v)):
        raise ValueError('CUDA required')
    qs,ks=cu_seqlens_q.tolist(),cu_seqlens_k.tolist()
    if len(qs)!=len(ks) or qs[0]!=0 or ks[0]!=0 or qs[-1]!=len(q) or ks[-1]!=len(k) or len(k)!=len(v):
        raise ValueError('Invalid sequence boundaries')
    pieces=[]
    for a,b,c,d in zip(qs,qs[1:],ks,ks[1:]):
        if not 0<b-a<=max_seqlen_q or not 0<d-c<=max_seqlen_k:
            raise ValueError('Invalid sequence length')
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            o=F.scaled_dot_product_attention(q[a:b].transpose(0,1)[None],k[c:d].transpose(0,1)[None],v[c:d].transpose(0,1)[None],scale=softmax_scale)
        pieces.append(o[0].transpose(0,1))
    return (torch.cat(pieces),)


def install():
    m=types.ModuleType('flash_attn_interface')
    m.__spec__=importlib.machinery.ModuleSpec(m.__name__,loader=None)
    m.flash_attn_varlen_func=varlen
    sys.modules[m.__name__]=m


def probe():
    install()
    from tavr.models.attention import flash_attention,flash_attention_videoref
    torch.manual_seed(42)
    tensors=[torch.randn(1,n,4,128,device='cuda',dtype=torch.bfloat16) for n in (31,31,31,17,17,17)]
    q,k,v,qr,kr,vr=tensors
    def math(q,k,v):
        with sdpa_kernel(SDPBackend.MATH):
            return F.scaled_dot_product_attention(q.transpose(1,2),k.transpose(1,2),v.transpose(1,2)).transpose(1,2)
    got=flash_attention_videoref(*tensors)
    expect=(math(q,torch.cat([k,kr],1),torch.cat([v,vr],1)),math(qr,kr,vr))
    errors=[]
    for a,b in zip(got,expect):
        torch.testing.assert_close(a,b,atol=.02,rtol=.02); errors.append((a-b).abs().max().item())
    qb=q.expand(2,-1,-1,-1).contiguous();kb=k.expand(2,-1,-1,-1).contiguous();vb=v.expand(2,-1,-1,-1).contiguous()
    torch.testing.assert_close(flash_attention(qb,kb,vb),math(qb,kb,vb),atol=.02,rtol=.02)
    return dict(gpu=torch.cuda.get_device_name(),torch=torch.__version__,max_abs_errors=errors,scope='Kernel math and reference routing; not perceptual equivalence')
