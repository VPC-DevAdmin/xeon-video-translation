"""Motion-aligned appearance handoff during silent outgoing-face tails only.

No preceding/following RGB frames are mixed. Both inputs depict the same point
in time. Bidirectional flow moves their features toward a common geometry
before the source replaces the generated face. Speech cores never enter here.
"""
POLICY = 'cuda-aligned-face-settle-v2'


def progress(indices, total):
    if total < 2:
        raise ValueError('Appearance handoff requires at least two settling frames')
    u=(indices.float() / (total - 1)).clamp(0, 1)
    return u*u*(3-2*u)


def morph(source, patch, forward, backward, amount):
    """forward maps source coordinates to patch; backward reverses that map."""
    import torch
    from .learned_diagnostics import warp
    if source.shape != patch.shape or source.ndim != 4 or source.shape[1] != 3:
        raise ValueError('Expected matching RGB face crops')
    if forward.shape != backward.shape or forward.shape != (len(source),2,*source.shape[-2:]):
        raise ValueError('Missing bidirectional face flow')
    if amount.shape != (len(source),) or not bool(torch.isfinite(amount).all()) or bool(((amount<0)|(amount>1)).any()):
        raise ValueError('Invalid handoff progress')
    if any(v.device != source.device for v in (patch,forward,backward,amount)):
        raise ValueError('Handoff tensors must share one device')
    u=amount[:,None,None,None]
    a,_=warp(patch.float(),forward*u)
    b,_=warp(source.float(),backward*(1-u))
    result=((1-u)*a+u*b).round().clamp(0,255).to(source.dtype)
    # Exact endpoints, including edges that grid_sample may round differently.
    result=torch.where(u==0,patch,result)
    return torch.where(u==1,source,result)


class AlignedHandoff:
    def __init__(self, face_parser):
        from . import learned_diagnostics
        if learned_diagnostics._engine is None:
            learned_diagnostics._engine=learned_diagnostics.Engine()
        self.flow=learned_diagnostics._engine.flow
        self.face_parser=face_parser
        self.rows=[]

    def apply(self, source, patch, roi, indices, total):
        import torch
        import torch.nn.functional as F
        from .learned_diagnostics import warp
        from .foreground import masks, HEAD_CLASSES, LIP_CLASSES
        if source.device.type != 'cuda' or patch.device.type != 'cuda':
            raise RuntimeError('Face handoff requires CUDA; CPU fallback is disabled')
        if any(p.device.type!='cuda' for p in [*self.flow.parameters(),*self.flow.buffers()]):
            raise RuntimeError('Face flow moved off CUDA')
        x,y,size=roi
        a=source[:,:,y:y+size,x:x+size];b=patch[:,:,y:y+size,x:x+size]
        small=lambda v:F.interpolate(v.float(),(256,256),mode='bilinear',align_corners=False,antialias=True)
        aa,bb=small(a)/127.5-1,small(b)/127.5-1
        f=self.flow(aa,bb,num_flow_updates=12)[-1]
        back=self.flow(bb,aa,num_flow_updates=12)[-1]
        labels,_=self.face_parser.parse(F.interpolate(a.float(),(512,512),mode='bilinear',align_corners=False).round().byte())
        patch_labels,_=self.face_parser.parse(F.interpolate(b.float(),(512,512),mode='bilinear',align_corners=False).round().byte())
        head=torch.isin(labels,labels.new_tensor(HEAD_CLASSES))[:,None]
        head=F.interpolate(head.float(),(256,256),mode='nearest')>0
        reverse,valid=warp(back,f)
        consistency=(f+reverse).norm(dim=1,keepdim=True)
        lip=torch.isin(labels,labels.new_tensor(LIP_CLASSES)) | torch.isin(patch_labels,patch_labels.new_tensor(LIP_CLASSES))
        lip=F.interpolate(lip[:,None].float(),(256,256),mode='nearest')
        lip=F.max_pool2d(lip,9,stride=1,padding=4)>0
        u=progress(indices,total)
        for i in range(len(a)):
            region=head[i]
            if int(region.sum())<100:raise ValueError('Unreliable face support during handoff')
            coverage=float((valid[i] & (consistency[i]<3))[region].float().mean())
            error=float(torch.quantile(consistency[i][region],.9))
            displacement=float(torch.quantile(f[i].norm(dim=0)[region[0]],.95))
            lip_coverage=float((valid[i] & (consistency[i]<3))[lip[i]].float().mean()) if bool(lip[i].any()) else None
            row={'tail_frame':int(indices[i]),'source_weight':float(u[i]),
                 'consistent_head_fraction':coverage,'consistent_lip_fraction':lip_coverage,'flow_error_p90':error,'displacement_p95':displacement}
            self.rows.append(row)
            if 0<float(u[i])<1 and (coverage<.75 or error>6 or displacement>24 or (lip_coverage is not None and lip_coverage<.75)):
                raise ValueError('Face handoff alignment is unreliable; review this tail instead of dissolving unaligned faces')
        up=lambda v:F.interpolate(v,(size,size),mode='bilinear',align_corners=False)*(size/256)
        changed=morph(a,b,up(f),up(back),u)
        alpha,_=masks(labels,patch_labels)
        alpha=F.interpolate(alpha,(size,size),mode='bilinear',align_corners=False)
        # Confine the morph to the broad head support; retain source background.
        changed=(changed.float()*alpha+a.float()*(1-alpha)).round().clamp(0,255).to(a.dtype)
        changed=torch.where(u[:,None,None,None]==0,b,changed)
        changed=torch.where(u[:,None,None,None]==1,a,changed)
        output=source.clone();output[:,:,y:y+size,x:x+size]=changed
        return output

    def audit(self):
        from .learned_diagnostics import ASSET_HASHES
        return {'policy':POLICY,'device':'cuda','cpu_offload':False,
                'flow_sha256':ASSET_HASHES['raft_small.pth'],'frames':self.rows,
                'exact_source_endpoint':True,'temporal_rgb_averaging':False,
                'alignment_thresholds_calibrated':False}
