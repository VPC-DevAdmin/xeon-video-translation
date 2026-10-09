"""CUDA face alignment matching the pinned LipForcing training geometry.

Pure tensor functions also accept CPU tensors for geometric parity tests.
Landmarks come from the existing GPU tracker. No images cross to host memory.
"""
def matrices(points, roi):
    import torch
    x,y,size=roi
    p=points.float()-points.new_tensor([x,y])
    target=p.new_tensor([[17,20],[58,20],[37.5,40]])*5.6
    c1=p.mean(1,keepdim=True);c2=target.mean(0,keepdim=True)
    a=p-c1;b=target-c2
    s1=a.flatten(1).std(1)[:,None,None];s2=b.flatten().std()
    if not torch.isfinite(p).all() or (s1<1).any():raise ValueError('Degenerate face landmarks')
    u,_,vh=torch.linalg.svd((a/s1).transpose(1,2)@(b/s2))
    v=vh.transpose(1,2)
    correction=torch.eye(2,device=p.device)[None].repeat(len(p),1,1)
    correction[:,1,1]=torch.linalg.det(v@u.transpose(1,2)).sign()
    r=(s2/s1)*(v@correction@u.transpose(1,2))
    t=c2[...,None]-(r@c1.transpose(1,2))
    m=torch.cat([r,t],2)
    # Reference aligner makes a 420x560 crop, then resizes to 512 square.
    scale=p.new_tensor([512/420,512/560])
    m=m*scale[None,:,None]
    m[:,:,2]+=(scale-1)/2
    return m


def warp(values, source_to_target, height, width, mode='bilinear'):
    import torch
    import torch.nn.functional as F
    n,_,sh,sw=values.shape
    bottom=source_to_target.new_tensor([0,0,1])[None,None].expand(n,1,3)
    inverse=torch.linalg.inv(torch.cat([source_to_target,bottom],1))
    yy,xx=torch.meshgrid(torch.arange(height,device=values.device),torch.arange(width,device=values.device),indexing='ij')
    coords=torch.stack([xx,yy,torch.ones_like(xx)]).float().flatten(1)
    sampling=(inverse[:,:2]@coords).transpose(1,2).reshape(n,height,width,2)
    sampling=sampling/sampling.new_tensor([max(sw-1,1),max(sh-1,1)])*2-1
    return F.grid_sample(values.float(),sampling,mode=mode,padding_mode='zeros',align_corners=True)


def inverse(matrix):
    import torch
    bottom=matrix.new_tensor([0,0,1])[None,None].expand(len(matrix),1,3)
    return torch.linalg.inv(torch.cat([matrix,bottom],1))[:,:2]


def restore(scene, generated, alpha, support, matrix, roi):
    import torch
    x,y,size=roi
    back=inverse(matrix)
    face=warp(generated,back,size,size)
    mask=warp(alpha,back,size,size).clamp(0,1)
    mask=mask*(warp(support.float(),back,size,size,mode='nearest')>0)
    # Conditioned pixels outside the alignment domain must never be pasted.
    valid=warp(torch.ones_like(alpha),back,size,size)
    mask=mask*(valid>.999)
    ramp=torch.arange(size,device=scene.device).float()
    ramp=torch.minimum(ramp,size-1-ramp).div(24).clamp(0,1)
    mask=mask*torch.minimum(ramp[:,None],ramp[None,:])[None,None]
    result=scene.clone();original=scene[:,:,y:y+size,x:x+size].float()
    result[:,:,y:y+size,x:x+size]=(face*mask+original*(1-mask)).round().clamp(0,255).to(scene.dtype)
    return result
