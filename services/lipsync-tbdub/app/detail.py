"""Opt-in, same-time source texture transfer outside the articulating face.

Only a high-frequency residual is transferred. No source mouth, low-frequency
expression, adjacent frame or independently generated candidate is blended in.
The tensor kernel is device independent for tests; the serving wrapper is CUDA only.
"""
POLICY = 'aligned-source-texture-v1'
SAFE_CLASSES = (2, 3, 4, 5, 6, 8, 9, 17, 18)


def transfer(source, generated, source_labels, generated_labels, forward, backward,
             strength=.35):
    import torch
    import torch.nn.functional as F
    from .learned_diagnostics import warp
    if (source.shape != generated.shape or source.ndim != 4 or source.shape[1] != 3
        or source.dtype != torch.uint8 or generated.dtype != torch.uint8):
        raise ValueError('Expected matching byte RGB batches')
    n, _, h, w = source.shape
    if (source_labels.shape != (n,h,w) or generated_labels.shape != (n,h,w)
        or forward.shape != (n,2,h,w) or backward.shape != forward.shape
        or any(v.device != source.device for v in (generated,source_labels,generated_labels,forward,backward))):
        raise ValueError('Missing matching labels and bidirectional flow')
    if not 0 <= strength <= .5:
        raise ValueError('Texture strength must be between zero and 0.5')
    if not bool(torch.isfinite(forward).all() & torch.isfinite(backward).all()):
        raise ValueError('Nonfinite detail alignment')
    # forward maps generated pixels to same-time source pixels.
    aligned, valid = warp(source.float()/255, forward)
    back, _ = warp(backward, forward)
    # Label interpolation is inappropriate for categorical maps.
    y,x=torch.meshgrid(torch.arange(h,device=source.device),torch.arange(w,device=source.device),indexing='ij')
    grid=torch.stack([2*(x[None]+forward[:,0])/(w-1)-1,2*(y[None]+forward[:,1])/(h-1)-1],-1)
    labels=F.grid_sample(source_labels[:,None].float(),grid,mode='nearest',align_corners=True)[:,0].long()
    supported=torch.isin(generated_labels,generated_labels.new_tensor(SAFE_CLASSES)) & (labels == generated_labels)
    # Lips, teeth and the lower facial anatomy remain entirely generated,
    # even if the parser mislabels a turned mouth as hair or skin.
    lips=torch.isin(generated_labels,generated_labels.new_tensor((11,12,13))) | torch.isin(labels,labels.new_tensor((11,12,13)))
    margin=max(3,round(min(h,w)*.065));margin+=1-margin%2
    protected=F.max_pool2d(lips[:,None].float(),margin,1,margin//2)>0
    protected[:,:,int(h*.55):]=True
    confidence=valid & ((forward+back).norm(dim=1,keepdim=True)<1.5*h/256)
    confidence &= forward.norm(dim=1,keepdim=True)<24*h/256
    g=generated.float()/255
    blur=lambda v:F.avg_pool2d(F.pad(v,(2,2,2,2),mode='replicate'),5,1)
    # A major lighting/expression mismatch is not a texture restoration case.
    confidence &= (blur(aligned)-blur(g)).abs().mean(1,keepdim=True)<.08
    eligible=confidence & supported[:,None] & ~protected
    eligible &= lips.flatten(1).any(1)[:,None,None,None]
    # Erode semantic support, then soften strictly inside it to avoid new seams.
    interior=-F.max_pool2d(F.pad(-eligible.float(),(2,2,2,2),value=0),5,1)
    alpha=F.avg_pool2d(interior,5,1,2)*eligible*strength
    residual=((aligned-blur(aligned))-(g-blur(g))).clamp(-12/255,12/255)
    result=((g+alpha*residual)*255).round().clamp(0,255).byte()
    result=torch.where(eligible.expand_as(g),result,generated)
    return result, {'eligible_pixels':int(eligible.sum()),'changed_pixels':int((result!=generated).any(1).sum()),
                    'protected_pixels_changed':int(((result!=generated).any(1) & protected[:,0]).sum()),
                    'eligible_fraction':float(eligible.float().mean())}


def preserve(source, generated, source_labels, generated_labels, strength):
    import torch
    import torch.nn.functional as F
    from . import learned_diagnostics
    if source.device.type != 'cuda' or generated.device.type != 'cuda':
        raise RuntimeError('Source detail preservation requires CUDA')
    if learned_diagnostics._engine is None:
        learned_diagnostics._engine=learned_diagnostics.Engine()
    flow=learned_diagnostics._engine.flow
    if any(p.device.type != 'cuda' for p in [*flow.parameters(),*flow.buffers()]):
        raise RuntimeError('Detail flow moved off CUDA')
    rows=[];outputs=[]
    with torch.inference_mode():
        for i in range(0,len(source),2):
            a,b=source[i:i+2],generated[i:i+2]
            small=lambda v:F.interpolate(v.float(),(256,256),mode='bilinear',align_corners=False,antialias=True)/127.5-1
            ga,sa=small(b),small(a)
            f=flow(ga,sa,num_flow_updates=12)[-1];back=flow(sa,ga,num_flow_updates=12)[-1]
            up=lambda v:F.interpolate(v,a.shape[-2:],mode='bilinear',align_corners=False)*(a.shape[-1]/256)
            restored,row=transfer(a,b,source_labels[i:i+2],generated_labels[i:i+2],up(f),up(back),strength)
            if row['protected_pixels_changed']:
                raise RuntimeError('Detail transfer changed protected mouth pixels')
            outputs.append(restored);rows.append({'start_frame':i,'frames':len(a),**row})
    return torch.cat(outputs), {'policy':POLICY,'strength':strength,'device':'cuda','cpu_offload':False,
        'flow_sha256':learned_diagnostics.ASSET_HASHES['raft_small.pth'],'rows':rows,
        'temporal_rgb_averaging':False,'beard_restoration_assessed':False,
        'quality_improvement_validated':False,'safe_classes':list(SAFE_CLASSES)}
