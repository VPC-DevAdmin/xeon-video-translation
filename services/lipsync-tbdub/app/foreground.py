"""Broad head support with exterior-only feathering on CUDA."""
import hashlib
import os
from pathlib import Path
import time

POLICY = 'head-union-exterior-cuda-v2'
WEIGHTS_SHA256 = '468e13ca13a9b43cc0881a9f99083a430e9c0a38abd935431d1c28ee94b26567'
FACE_CLASSES = (1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13)
LIP_CLASSES = (11, 12, 13)


HEAD_CLASSES = (*FACE_CLASSES, 9, 14, 17, 18)


def masks(source, generated, feather=17):
    """Keep the rendered head opaque; feather only outside its silhouette.

    Skin, lips, beard/hair, ears and neck belong to one continuous edit region.
    A source-only skin mask can cut through the translated mouth on a turn.
    Union both silhouettes, bounded by a source-head neighborhood, and close
    small segmentation holes. No internal lip/beard feather or temporal image
    blending. The exterior margin accommodates changed mouth silhouettes.
    """
    import torch
    import torch.nn.functional as F
    if source.shape != generated.shape or source.ndim != 3 or source.device != generated.device:
        raise ValueError('Expected matching source/generated segmentation maps')
    if feather < 1 or feather % 2 == 0:
        raise ValueError('Use an odd mask feather width')
    source_head = torch.isin(source, source.new_tensor(HEAD_CLASSES))[:, None]
    generated_head = torch.isin(generated, generated.new_tensor(HEAD_CLASSES))[:, None]
    neighborhood = F.max_pool2d(source_head.float(), 33, stride=1, padding=16) > 0
    head = source_head | (generated_head & neighborhood)
    # Close small false background holes, including mouth interiors and beard.
    # Replicate padding prevents erosion at a crop edge.
    dilated = F.max_pool2d(head.float(), 17, stride=1, padding=8)
    closed = -F.max_pool2d(F.pad(-dilated, (8,8,8,8), mode='replicate'), 17, stride=1)
    head = head | (closed > 0)
    expanded = F.max_pool2d(head.float(), feather, stride=1, padding=feather//2)
    exterior = F.avg_pool2d(expanded, feather, stride=1, padding=feather//2)
    alpha = torch.where(head, torch.ones_like(exterior), exterior)
    return alpha, alpha > 0


class FaceParser:
    def __init__(self):
        import torch
        from .face_parsing import BiSeNet
        if not torch.cuda.is_available():
            raise RuntimeError('Face compositing requires CUDA; CPU fallback is disabled')
        root = Path(os.environ.get('TBDUB_FACE_PARSE_DIR', '/models/musetalk/face-parse-bisent'))
        path = root/'79999_iter.pth'
        if hashlib.sha256(path.read_bytes()).hexdigest() != WEIGHTS_SHA256:
            raise RuntimeError('Face parsing checkpoint differs from the validated model')
        self.net = BiSeNet(resnet_path=None, n_classes=19).cuda().eval()
        self.net.load_state_dict(torch.load(path, map_location='cuda', weights_only=True), strict=True)
        self.mean = torch.tensor([.485, .456, .406], device='cuda')[None, :, None, None]
        self.std = torch.tensor([.229, .224, .225], device='cuda')[None, :, None, None]

    def audit(self):
        if any(p.device.type != 'cuda' for p in [*self.net.parameters(), *self.net.buffers()]):
            raise RuntimeError('Face parser moved off CUDA')
        return {'policy': POLICY, 'device': 'cuda', 'checkpoint_sha256': WEIGHTS_SHA256,
                'cpu_offload': False, 'background_from_source': True}

    def parse(self, crops, batch_size=8):
        import torch
        self.audit()
        if crops.device.type != 'cuda' or crops.ndim != 4 or crops.shape[1:] != (3, 512, 512):
            raise ValueError('Face parser needs CUDA RGB 512px crops')
        started = time.perf_counter()
        parsed = []
        with torch.inference_mode():
            for i in range(0, len(crops), batch_size):
                values = (crops[i:i+batch_size].float()/255-self.mean)/self.std
                parsed.append(self.net(values)[0].argmax(1).byte())
        torch.cuda.synchronize()
        return torch.cat(parsed), time.perf_counter()-started


def stabilize_masks(alpha, rois):
    """Three-frame median of exterior mattes in source-frame coordinates.

    Preserve every currently opaque head pixel. Only alpha is filtered; RGB
    images are never averaged. Caller must split shots before invoking this.
    """
    import torch
    import torch.nn.functional as F
    if alpha.ndim != 4 or alpha.shape[1] != 1 or len(alpha) != len(rois):
        raise ValueError('Missing tracked matte coordinates')
    h,w=alpha.shape[-2:]
    yy,xx=torch.meshgrid(torch.arange(h,device=alpha.device),torch.arange(w,device=alpha.device),indexing='ij')
    result=[]
    for i,(x,y,size) in enumerate(rois):
        aligned=[alpha[i:i+1]]
        for j in (i-1,i+1):
            if not 0<=j<len(alpha):continue
            a,b,s=rois[j]
            # Abrupt alignment changes need a fresh matte, not carried state.
            if max(abs(x-a),abs(y-b),abs(size-s)) > .2*size:continue
            grid=torch.stack([2*(x+size*(xx+.5)/w-a)/s-1,
                              2*(y+size*(yy+.5)/h-b)/s-1],-1).float()[None]
            aligned.append(F.grid_sample(alpha[j:j+1],grid,mode='bilinear',padding_mode='zeros',align_corners=False))
        if len(aligned)==3:
            median=torch.stack(aligned).median(0).values
            # Bound exterior changes to the existing head's 16px neighborhood.
            guard=F.max_pool2d((alpha[i:i+1]==1).float(),33,stride=1,padding=16)
            filtered=torch.where(alpha[i:i+1]==1,torch.ones_like(median),median*guard)
        else:filtered=alpha[i:i+1]
        result.append(filtered)
    values=torch.cat(result)
    return values,values>0
