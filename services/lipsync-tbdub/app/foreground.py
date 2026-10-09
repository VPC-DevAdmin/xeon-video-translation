"""Source-defined face support, with CUDA inference and no rectangular fallback."""
import hashlib
import os
from pathlib import Path
import time

POLICY = 'source-face-mask-cuda-v1'
WEIGHTS_SHA256 = '468e13ca13a9b43cc0881a9f99083a430e9c0a38abd935431d1c28ee94b26567'
FACE_CLASSES = (1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13)
LIP_CLASSES = (11, 12, 13)


def masks(source, generated, feather=17):
    """Inward feather on source face; opaque source/generated lip union.

    Keep source hair/beard except immediately around edited lips. Background,
    neck and clothes never enter the support. No temporal image blending.
    """
    import torch
    import torch.nn.functional as F
    if source.shape != generated.shape or source.ndim != 3 or source.device != generated.device:
        raise ValueError('Expected matching source/generated segmentation maps')
    if feather < 1 or feather % 2 == 0:
        raise ValueError('Use an odd mask feather width')
    face = torch.isin(source, source.new_tensor(FACE_CLASSES))[:, None]
    foreground = torch.isin(source, source.new_tensor((*FACE_CLASSES, 17)))[:, None]
    lip = torch.isin(source, source.new_tensor(LIP_CLASSES)) | torch.isin(generated, generated.new_tensor(LIP_CLASSES))
    # The lip union prevents blending an old mouth through a new mouth shape.
    lip = F.max_pool2d(lip[:, None].float(), 9, stride=1, padding=4) > 0
    lip &= foreground
    coverage = F.avg_pool2d(face.float(), feather, stride=1, padding=feather//2)
    alpha = ((coverage-.5)*2).clamp(0, 1)*face
    return torch.where(lip, torch.ones_like(alpha), alpha), foreground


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
