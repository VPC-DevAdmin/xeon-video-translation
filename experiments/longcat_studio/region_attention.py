"""Flash-SDPA pooling for LongCat's per-person reference attention regions.

Computes the same softmax-weighted regional probabilities without allocating
the full query-by-reference matrix, cloning it per person or flushing CUDA's
allocator inside the neural network. BF16 numerical parity is measured.
"""


def region_attention(noise_q, ref_k, ref_target_masks, attn_bias=None):
    import torch
    import torch.nn.functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel
    if attn_bias is not None:raise ValueError('Region attention bias is not supported by this qualified path')
    if any(x.device.type!='cuda' for x in (noise_q,ref_k,ref_target_masks)):
        raise ValueError('Reference attention stays on CUDA')
    batch,queries,heads,dim=noise_q.shape
    masks=ref_target_masks.to(noise_q.dtype)
    if masks.shape[0]>dim or masks.shape[1]!=ref_k.shape[1] or (masks.sum(-1)<=0).any():
        raise ValueError('Invalid reference speaker masks')
    # Upstream scales the BF16 query before matrix multiplication.
    q=(noise_q*(1/dim**.5)).transpose(1,2)
    k=ref_k.to(noise_q.dtype).transpose(1,2)
    values=F.pad(masks.T,(0,dim-masks.shape[0]))[None,None].expand(batch,heads,-1,-1).contiguous()
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        pooled=F.scaled_dot_product_attention(q,k,values,dropout_p=0.,scale=1.)
    pooled=pooled[...,:masks.shape[0]]/masks.sum(-1)
    return pooled.mean(1).permute(2,0,1).reshape(-1,queries)


def install():
    import longcat_video.audio_process.torch_utils as utils
    utils.calculate_x_ref_attn_map=region_attention


def probe(path):
    import json
    from pathlib import Path
    import torch
    torch.manual_seed(42)
    q=torch.randn(1,769,16,128,device='cuda',dtype=torch.bfloat16)
    k=torch.randn(1,127,16,128,device='cuda',dtype=torch.bfloat16)
    masks=torch.zeros(2,127,device='cuda',dtype=torch.bfloat16);masks[0,:57]=1;masks[1,69:]=1
    logits=(q*(1/128**.5)).transpose(1,2)@k.transpose(1,2).transpose(-2,-1)
    probability=logits.softmax(-1)
    expected=torch.cat([(probability*m[None,None,None]).sum(-1).div(m.sum()).permute(0,2,1).mean(-1)
                        for m in masks],0)
    actual=region_attention(q,k,masks)
    difference=(actual.float()-expected.float()).abs()
    relative=difference/expected.float().abs().clamp_min(1e-6)
    torch.testing.assert_close(actual,expected,atol=1e-4,rtol=.02)
    report=dict(policy='longcat-flash-region-pooling-v1',gpu=torch.cuda.get_device_name(),dtype='bfloat16',
        max_abs_error=float(difference.max()),max_relative_error=float(relative.max()),
        unmasked_reference_formula=True,cpu_tensor_processing=False,
        scope='Kernel mathematical/numerical comparison; whole-video quality needs review')
    Path(path).write_text(json.dumps(report,indent=2));print(json.dumps(report))


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);probe(p.parse_args().output)
