"""Advisory hard-shot detector on NVDEC/CUDA; never alters frames."""


def detect(path):
    import torch
    import torch.nn.functional as F
    from .decoder import SequentialCudaDecoder
    from .engine import media_checksum
    dec=SequentialCudaDecoder(path);small=[];count=0
    with torch.inference_mode():
        while count<len(dec):
            batch=dec.read(min(4,len(dec)-count))
            small.append(F.interpolate(batch.float(),(36,64),mode='area'))
            count+=len(batch)
        frames=torch.cat(small)
        delta=(frames[1:]-frames[:-1]).abs().mean((1,2,3))
        limit=max(45.,float(delta.median())*8)
        cuts=(torch.nonzero(delta>limit).flatten()+1).cpu().tolist()
    return {'policy':'cuda-shot-boundaries-v1','source_sha256':media_checksum(path),
        'device':'cuda','cut_frames':cuts,'frames':count,'threshold':limit,'advisory':True}
