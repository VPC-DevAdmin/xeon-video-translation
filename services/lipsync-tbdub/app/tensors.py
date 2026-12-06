"""GPU color matching and fixed-border paste-back; functions also support CPU parity tests."""

def rgb_to_lab(rgb):
    import torch
    # Same D65 / 2-degree matrices as scikit-image's upstream reference.
    rgb = rgb.float()
    linear = torch.where(rgb > .04045, ((rgb+.055)/1.055).pow(2.4), rgb/12.92)
    matrix = rgb.new_tensor([[.412453,.357580,.180423],[.212671,.715160,.072169],[.019334,.119193,.950227]])
    xyz = torch.einsum('ij,njhw->nihw', matrix, linear) / rgb.new_tensor([.95047,1,1.08883])[None,:,None,None]
    f = torch.where(xyz > .008856, xyz.clamp_min(0).pow(1/3), 7.787*xyz+16/116)
    return torch.stack([116*f[:,1]-16,500*(f[:,0]-f[:,1]),200*(f[:,1]-f[:,2])],dim=1)


def lab_to_rgb(lab):
    import torch
    y=(lab[:,0]+16)/116
    f=torch.stack([lab[:,1]/500+y,y,y-lab[:,2]/200],dim=1)
    # scikit-image clips negative Z before conversion.
    f[:,2].clamp_min_(0)
    xyz=torch.where(f > .2068966,f.pow(3),(f-16/116)/7.787)
    xyz=xyz*lab.new_tensor([.95047,1,1.08883])[None,:,None,None]
    matrix=lab.new_tensor([[3.24048134,-1.53715152,-.49853633],[-.96925495,1.87599,.04155593],[.05564664,-.20404134,1.05731107]])
    linear=torch.einsum('ij,njhw->nihw',matrix,xyz)
    return torch.where(linear > .0031308,1.055*linear.clamp_min(0).pow(1/2.4)-.055,12.92*linear).clamp(0,1)


def match_color(generated, reference):
    gen,ref=rgb_to_lab(generated),rgb_to_lab(reference)
    gm,rm=gen.mean((-2,-1),keepdim=True),ref.mean((-2,-1),keepdim=True)
    gs,rs=gen.std((-2,-1),correction=0,keepdim=True),ref.std((-2,-1),correction=0,keepdim=True)
    import torch
    corrected=torch.where(gs > 1e-6,(gen-gm)*(rs/gs.clamp_min(1e-6))+rm,rm)
    return lab_to_rgb(corrected)


def lower_face_mask(lower_face, roi, resolution, device):
    """Soft disc over the mouth and jaw of each frame, in crop pixels at `resolution`.

    `lower_face` holds one (centre x, centre y, radius) per frame in source-frame
    pixels; a radius of zero keeps the whole crop. The disc is opaque to 75% of
    its radius and fades to nothing at the rim.
    """
    import torch
    x,y,size=roi
    values=torch.as_tensor(lower_face,dtype=torch.float32,device=device)
    grid=(torch.arange(resolution,device=device,dtype=torch.float32)+.5)*(size/resolution)
    dx=grid[None,None,:]+x-values[:,0,None,None]
    dy=grid[None,:,None]+y-values[:,1,None,None]
    radius=values[:,2,None,None]
    t=((1-torch.sqrt(dx*dx+dy*dy)/radius.clamp_min(1))/.25).clamp(0,1)
    mask=t*t*(3-2*t)
    return torch.where(radius>0,mask,torch.ones_like(mask))[:,None]


def composite(source, generated, roi, feather=24, lower_face=None):
    import torch
    import torch.nn.functional as F
    x,y,size=roi
    if source.ndim!=4 or generated.ndim!=4 or source.shape[1]!=3 or generated.shape[1]!=3 or source.shape[0]!=generated.shape[0] or source.device!=generated.device:
        raise ValueError('Expected matching NCHW RGB batches on the same device')
    height,width=source.shape[-2:]
    left,top,right,bottom=max(0,x),max(0,y),min(width,x+size),min(height,y+size)
    if size<2 or left>=right or top>=bottom or not 0<feather<size/2:
        raise ValueError('Invalid square crop or feather')
    ramp=torch.arange(size,device=source.device,dtype=torch.float32)
    ramp=torch.minimum(ramp,size-1-ramp).div(feather).clamp(0,1)
    mask=torch.minimum(ramp[:,None],ramp[None,:])[None,None]
    if lower_face is not None:
        # A crop larger than the model's render would come back visibly softer
        # than the source, so only the mouth and jaw are taken from the render;
        # eyes, forehead, hair and background stay the source's own pixels.
        resolution=min(size,512)
        face=lower_face_mask(lower_face,roi,resolution,source.device)
        mask=mask*F.interpolate(face,size=(size,size),mode='bilinear',align_corners=False)
    # Enlarging: bicubic keeps edges crisper than bilinear. Reducing: antialiased bilinear as before.
    if size>generated.shape[-1]:
        resized=F.interpolate(generated.float(),size=(size,size),mode='bicubic',align_corners=False).clamp(0,255)
    else:
        resized=F.interpolate(generated.float(),size=(size,size),mode='bilinear',align_corners=False,antialias=True)
    output=source.clone()
    # A crop may extend past the frame (close-up faces): only its in-frame part is written.
    resized=resized[:,:,top-y:bottom-y,left-x:right-x]
    mask=mask[:,:,top-y:bottom-y,left-x:right-x]
    region=source[:,:,top:bottom,left:right].float()
    output[:,:,top:bottom,left:right]=(resized*mask+region*(1-mask)).round().clamp(0,255).to(source.dtype)
    return output


def crop_square(frames, roi):
    """Square crop that may extend past the frame; pixels outside mirror the frame edge."""
    import torch.nn.functional as F
    x,y,size=roi
    height,width=frames.shape[-2:]
    left,top,right,bottom=max(0,x),max(0,y),min(width,x+size),min(height,y+size)
    if size<2 or left>=right or top>=bottom:
        raise ValueError('Invalid square crop')
    inner=frames[:,:,top:bottom,left:right]
    pad=(left-x,x+size-right,top-y,y+size-bottom)
    if not any(pad):
        return inner
    mirrored=max(pad[0],pad[1])<inner.shape[-1] and max(pad[2],pad[3])<inner.shape[-2]
    return F.pad(inner.float(),pad,mode='reflect' if mirrored else 'replicate')


def preprocess_video(video, torch_dtype, device, min_value=-1, max_value=1, pattern='B C T H W'):
    """Batch the upstream image normalization without PIL or host transfers."""
    if video.ndim!=4 or video.shape[1]!=3 or pattern!='B C T H W':
        raise ValueError('Expected TCHW video and B C T H W output')
    converted=video.to(dtype=torch_dtype,device=device)
    # Cast before scaling, matching upstream BF16 normalization exactly.
    return (converted*((max_value-min_value)/255)+min_value).permute(1,0,2,3).unsqueeze(0)


def copy_face_patch(source, patch, roi):
    """Copy an already feathered face region without blending two mouths."""
    x, y, size = roi
    if (source.ndim != 4 or source.shape != patch.shape or source.shape[1] != 3
            or source.device != patch.device or source.dtype != patch.dtype):
        raise ValueError('Expected matching full-scene RGB batches')
    height, width = source.shape[-2:]
    left, top, right, bottom = max(0, x), max(0, y), min(width, x + size), min(height, y + size)
    if size < 2 or left >= right or top >= bottom:
        raise ValueError('Patch crop is outside the video')
    result = source.clone()
    result[:, :, top:bottom, left:right] = patch[:, :, top:bottom, left:right]
    return result


def mouth_interior_mask(generated, lower_face, roi):
    """1 where a render frame shows the inside of the mouth (opening and teeth), else 0.

    The restorer redraws a thin strip of small teeth as a few large ones, so the
    mouth's interior must stay as rendered. It is found from the render itself:
    the dark opening inside an ellipse where the mouth sits in the mouth-and-jaw
    disc, grown far enough to take in the teeth that border it. `generated` is
    0..255 NCHW; returns N×1×H×W floats at the render's size, feathered.
    """
    import torch
    import torch.nn.functional as F
    x,y,size=roi
    count,_,height,width=generated.shape
    scale=height/size
    disc=torch.tensor(lower_face,dtype=torch.float32,device=generated.device).view(count,3)
    face=(disc[:,2]*scale/1.1).view(count,1,1,1)             # eye distance in render pixels
    cx=((disc[:,0]-x)*scale).view(count,1,1,1)
    cy=((disc[:,1]-y)*scale).view(count,1,1,1)-.3*face       # the mouth is above the disc's centre
    grid_y,grid_x=torch.meshgrid(torch.arange(height,device=generated.device,dtype=torch.float32),
        torch.arange(width,device=generated.device,dtype=torch.float32),indexing='ij')
    ellipse=(((grid_x-cx)/(.6*face).clamp_min(1))**2+((grid_y-cy)/(.4*face).clamp_min(1))**2<=1)&(face>0)
    typical=float(face[face>0].median()) if bool((face>0).any()) else 0.
    if typical<=0:
        return torch.zeros(count,1,height,width,device=generated.device)
    odd=lambda value: max(3,int(round(value))|1)
    rgb=generated.float()
    luma=.299*rgb[:,0:1]+.587*rgb[:,1:2]+.114*rgb[:,2:3]
    # Averaged first so single dark hairs in a beard do not count as the opening.
    k=odd(.06*typical); dark=(F.avg_pool2d(luma,k,1,k//2)<60)&ellipse
    k=odd(.2*typical); interior=F.max_pool2d(dark.float(),k,1,k//2)*ellipse
    k=odd(.06*typical); return F.avg_pool2d(interior,k,1,k//2)


def add_restored_detail(generated, restored, strength=1.0, coarse=8, protect=None):
    """The restorer's texture and edges on the render's own shape, colour and lighting.

    Both images are split at 1/`coarse` of the restorer's size. The coarse part
    (where the lips and jaw are, skin tone, lighting) is the render's; everything
    finer (stubble, lip and teeth edges) is the restorer's. So the restorer cannot
    move the mouth or shift colour, and the fine band is wide enough to be a
    coherent texture: taking only the top octave leaves a crosshatch pattern.
    Both inputs are 0..255 NCHW; returns uint8 at `restored`'s size.
    """
    import torch.nn.functional as F
    size=restored.shape[-2:]; small=(max(8,size[0]//coarse),max(8,size[1]//coarse))
    low=lambda image: F.interpolate(F.interpolate(image,size=small,mode='area'),size=size,mode='bicubic',align_corners=False)
    base=F.interpolate(generated.float(),size=size,mode='bicubic',align_corners=False).clamp(0,255)
    fine=restored.float()
    mixed=low(base)+fine-low(fine)
    amount=strength
    if protect is not None:
        # `protect` marks pixels that must stay exactly the render (the mouth's interior).
        amount=strength*(1-F.interpolate(protect.float(),size=size,mode='bilinear',align_corners=False))
    return (base+amount*(mixed-base)).round().clamp(0,255).byte()
