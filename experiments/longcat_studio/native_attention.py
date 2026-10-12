"""FlashAttention call compatibility using PyTorch's native CUDA flash SDPA.

The upstream attention math and masks are preserved. This avoids installing an
older external attention extension that does not target Blackwell SM120.
"""
import importlib.machinery
import sys
import types


def flash_attn_func(q, k, v, dropout_p=0., softmax_scale=None, causal=False, **kwargs):
    import torch
    import torch.nn.functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel
    if any(t.device.type != 'cuda' for t in (q, k, v)) or dropout_p != 0:
        raise ValueError('Inference attention requires CUDA tensors and zero dropout')
    if kwargs:
        raise ValueError('Unsupported attention flags: ' + ','.join(kwargs))
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        result = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
            dropout_p=0., is_causal=causal, scale=softmax_scale)
    return result.transpose(1, 2).contiguous()


def flash_attn_varlen_func(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q,
                           max_seqlen_k, dropout_p=0., softmax_scale=None, causal=False, **kwargs):
    import torch
    # Only small sequence-length metadata reaches the host; Q/K/V stay CUDA.
    qs = cu_seqlens_q.tolist(); ks = cu_seqlens_k.tolist()
    if len(qs) != len(ks) or qs[0] != 0 or ks[0] != 0 or qs[-1] != q.shape[0] or ks[-1] != k.shape[0]:
        raise ValueError('Invalid packed attention lengths')
    pieces = []
    for i in range(len(qs) - 1):
        if qs[i+1] <= qs[i] or ks[i+1] <= ks[i]:
            raise ValueError('Empty packed attention sequence')
        pieces.append(flash_attn_func(q[qs[i]:qs[i+1]][None], k[ks[i]:ks[i+1]][None],
            v[ks[i]:ks[i+1]][None], dropout_p, softmax_scale, causal, **kwargs)[0])
    return torch.cat(pieces)


def install():
    module = types.ModuleType('flash_attn')
    module.__spec__ = importlib.machinery.ModuleSpec('flash_attn', loader=None)
    module.flash_attn_func = flash_attn_func
    module.flash_attn_varlen_func = flash_attn_varlen_func
    sys.modules['flash_attn'] = module


def probe(output):
    import json
    from pathlib import Path
    import torch
    import torch.nn.functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel
    torch.manual_seed(42)
    q = torch.randn(2, 37, 4, 128, device='cuda', dtype=torch.bfloat16)
    k = torch.randn(2, 43, 4, 128, device='cuda', dtype=torch.bfloat16); v = torch.randn_like(k)
    actual = flash_attn_func(q, k, v)
    with sdpa_kernel(SDPBackend.MATH):
        expected = F.scaled_dot_product_attention(q.transpose(1,2), k.transpose(1,2), v.transpose(1,2)).transpose(1,2)
    error = float((actual - expected).abs().max())
    torch.testing.assert_close(actual, expected, atol=.02, rtol=.02)
    packed_q = torch.cat([q[0,:17], q[1,:29]])
    packed_k = torch.cat([k[0,:23], k[1,:31]]); packed_v = torch.cat([v[0,:23], v[1,:31]])
    packed = flash_attn_varlen_func(packed_q, packed_k, packed_v,
        torch.tensor([0,17,46],device='cuda',dtype=torch.int32),
        torch.tensor([0,23,54],device='cuda',dtype=torch.int32),29,31)
    direct = torch.cat([flash_attn_func(q[0:1,:17],k[0:1,:23],v[0:1,:23])[0],
                        flash_attn_func(q[1:2,:29],k[1:2,:31],v[1:2,:31])[0]])
    torch.testing.assert_close(packed, direct, atol=0, rtol=0)
    report = dict(policy='longcat-native-flash-sdpa-v1', gpu=torch.cuda.get_device_name(),
        torch=torch.__version__, cuda=torch.version.cuda, dtype='bfloat16',
        max_abs_error_against_math=error, packed_padding_parity=True,
        scope='Kernel tests; not whole-model or perceptual equivalence')
    Path(output).write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser();p.add_argument('--output',required=True)
    probe(p.parse_args().output)
