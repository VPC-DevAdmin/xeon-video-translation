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


def match_face_color(generated, reference, lower_face, roi):
    """Give the render the source's tone over the jaw and cheeks it is pasted onto.

    Whole-crop statistics are dominated by background and clothing, so two render
    windows of one speaker could come back with visibly different skin and beard
    tone and the picture jumped where they join. Here lightness and colour are
    matched to the same frame of the source inside the mouth-and-jaw disc, leaving
    out the mouth itself (whose opening legitimately differs). Inputs are 0..1 NCHW
    and may differ in size.
    """
    import torch
    def weights(image):
        count,_,height,width=image.shape
        disc=lower_face_mask(lower_face,roi,height,image.device)
        values=torch.as_tensor(lower_face,dtype=torch.float32,device=image.device).view(count,3)
        scale=height/roi[2]
        face=(values[:,2]*scale/1.1).view(count,1,1,1).clamp_min(1)
        cx=((values[:,0]-roi[0])*scale).view(count,1,1,1)
        cy=((values[:,1]-roi[1])*scale).view(count,1,1,1)-.3*face
        grid=torch.arange(height,device=image.device,dtype=torch.float32)+.5
        mouth=((grid[None,None,None,:]-cx)/(.7*face))**2+((grid[None,None,:,None]-cy)/(.5*face))**2<=1
        return disc*(~mouth)*(values[:,2]>0).view(count,1,1,1)
    def statistics(lab,weight):
        total=weight.sum((-2,-1),keepdim=True).clamp_min(1e-6)
        mean=(lab*weight).sum((-2,-1),keepdim=True)/total
        return mean,(((lab-mean)**2*weight).sum((-2,-1),keepdim=True)/total).sqrt(),total
    gen,ref=rgb_to_lab(generated),rgb_to_lab(reference)
    gm,gs,area=statistics(gen,weights(generated))
    rm,rs,_=statistics(ref,weights(reference))
    # Contrast is nudged, not forced: the render's mouth shapes change the shading a little.
    gain=(rs/gs.clamp_min(1e-6)).clamp(.85,1.2)
    import os
    if os.environ.get('TBDUB_TONE_SMOOTH','0')=='1':
        gain=hold_gain(gain,area>64)
    corrected=(gen-gm)*gain+rm
    return torch.where(area>64,lab_to_rgb(corrected),generated).clamp(0,1)


def lower_face_mask(lower_face, roi, resolution, device, limit=None):
    """Soft disc over the mouth and jaw of each frame, in crop pixels at `resolution`.

    `lower_face` holds one (centre x, centre y, radius) per frame in source-frame
    pixels; a radius of zero keeps the whole crop. The disc is opaque to 75% of
    its radius and fades to nothing at the rim.

    `limit` (one (nose x, nose y, down x, down y, face size) per frame, see
    `geometry.upper_limit`) cuts the disc off above the nose: nothing at the nose
    tip and above, everything from a quarter of a face size below it. `composite`
    applies that cut to fine texture only.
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
    mask=torch.where(radius>0,mask,torch.ones_like(mask))
    if limit is not None:
        line=torch.as_tensor(limit,dtype=torch.float32,device=device).view(-1,5)
        below=((grid[None,None,:]+x-line[:,0,None,None])*line[:,2,None,None]+(grid[None,:,None]+y-line[:,1,None,None])*line[:,3,None,None])/line[:,4,None,None].clamp_min(1)
        s=(below/.25).clamp(0,1)
        mask=mask*torch.where(line[:,4,None,None]>0,s*s*(3-2*s),torch.ones_like(s))
    return mask[:,None]


def composite(source, generated, roi, feather=24, lower_face=None, limit=None):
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
        if limit is not None:
            # Above the nose tip only the render's coarse image (shape, shading, motion) is
            # used; the fine skin texture there stays the source's. Cutting the whole render
            # off at the nose instead made the cheeks ripple where two motions were mixed.
            fine=mask*F.interpolate(lower_face_mask(lower_face,roi,resolution,source.device,limit),size=(size,size),mode='bilinear',align_corners=False)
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
    if lower_face is not None and limit is not None:
        fine=fine[:,:,top-y:bottom-y,left-x:right-x]
        small=(max(8,(bottom-top)//10),max(8,(right-left)//10))
        low=lambda image: F.interpolate(F.interpolate(image,size=small,mode='area'),size=image.shape[-2:],mode='bicubic',align_corners=False)
        render_low,source_low=low(resized),low(region)
        shade=render_low-source_low
        import os
        if os.environ.get('TBDUB_SHADING_HOLD','0')=='1':
            shade=hold_shading(shade,mouth_weights([[d[0]-left,d[1]-top,d[2]] for d in lower_face],shade.shape[-2],shade.shape[-1],shade.device),[[float(d[0]),float(d[1])] for d in lower_face])
        mixed=region+mask*shade+fine*((resized-render_low)-(region-source_low))
        import os
        if os.environ.get('TBDUB_SOURCE_TEXTURE','1')=='1':
            mixed=mixed+source_texture_weight(resized,region,fine,lower_face,left,top)*((region-gaussian_blur(region,2.))-(resized-gaussian_blur(resized,2.)))
    else:
        mixed=resized*mask+region*(1-mask)
    output[:,:,top:bottom,left:right]=mixed.round().clamp(0,255).to(source.dtype)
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


def copy_face_patch(source, patch, roi, weight=None):
    """Copy an already feathered face region onto the source.

    `weight` (one value per frame, 0..1) fades the patch toward the source's own
    pixels, so a rendered face eases back to the original instead of switching.
    """
    import torch
    x, y, size = roi
    if (source.ndim != 4 or source.shape != patch.shape or source.shape[1] != 3
            or source.device != patch.device or source.dtype != patch.dtype):
        raise ValueError('Expected matching full-scene RGB batches')
    height, width = source.shape[-2:]
    left, top, right, bottom = max(0, x), max(0, y), min(width, x + size), min(height, y + size)
    if size < 2 or left >= right or top >= bottom:
        raise ValueError('Patch crop is outside the video')
    result = source.clone()
    region = patch[:, :, top:bottom, left:right].float()
    own = source[:, :, top:bottom, left:right].float()
    # The patch is a second encoding of the same scene: a soft edge keeps the
    # square's outline from showing against the surrounding picture.
    feather = max(1, min(24, size//4))
    ramp = torch.arange(size, device=source.device, dtype=torch.float32)
    ramp = torch.minimum(ramp, size-1-ramp).add(1).div(feather).clamp(0, 1)
    w = torch.minimum(ramp[:, None], ramp[None, :])[None, None][:, :, top-y:bottom-y, left-x:right-x]
    if weight is not None:
        extra = weight.to(source.device, dtype=torch.float32)
        w = w*(extra[:, :, top:bottom, left:right] if extra.ndim == 4 else extra.view(-1, 1, 1, 1))
    result[:, :, top:bottom, left:right] = (own + w*(region-own)).round().clamp(0, 255).to(source.dtype)
    return result


def fade_weights(start, frames, length, rising):
    """Smooth 0..1 ramp over `length` frames, for frames start..start+frames-1 of it."""
    import torch
    t = ((torch.arange(start, start+frames, dtype=torch.float32)+1)/(length+1)).clamp(0, 1)
    t = t*t*(3-2*t)
    return t if rising else 1-t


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


def mouth_weights(discs, height, width, device):
    """1 over the lips of each frame's mouth-and-jaw disc, feathered to 0 (N x 1 x H x W)."""
    import torch
    values = torch.as_tensor(discs, dtype=torch.float32, device=device).view(-1, 3)
    face = (values[:, 2]/1.1).view(-1, 1, 1, 1).clamp_min(1)
    cx = values[:, 0].view(-1, 1, 1, 1)
    cy = values[:, 1].view(-1, 1, 1, 1) - .3*face
    xs = torch.arange(width, device=device, dtype=torch.float32)+.5
    ys = torch.arange(height, device=device, dtype=torch.float32)+.5
    distance = (((xs[None, None, None, :]-cx)/(.55*face))**2+((ys[None, None, :, None]-cy)/(.4*face))**2).sqrt()  # lips only, not cheeks
    t = ((1.3-distance)/.3).clamp(0, 1)
    return t*t*(3-2*t)*(values[:, 2] > 0).view(-1, 1, 1, 1)


def mouth_difference(first, second, discs):
    """Mean absolute difference between two renderings inside the mouth, one value per frame (0..255)."""
    import torch
    values = []
    for i in range(0, len(first), 4):
        mask = mouth_weights(discs[i:i+4], first.shape[-2], first.shape[-1], first.device)
        gap = (first[i:i+4].float()-second[i:i+4].float()).abs().mean(1, keepdim=True)
        values.append((gap*mask).sum((1, 2, 3))/mask.sum((1, 2, 3)).clamp_min(1))
    return torch.cat(values)


def blend_weights(weight, discs, height, width, device, quick_mouth=False):
    """Per-pixel weights for fading one rendering of a face into another.

    Skin and beard fade with `weight` (one 0..1 value per frame). The mouth does not:
    two mouths in different shapes blended together show as ghosted lips and teeth,
    so inside the mouth the picture switches whole at the half-way point. `discs` is
    one (centre x, centre y, radius) mouth-and-jaw disc per frame in frame pixels
    (radius 0: no mouth known, plain fade). Returns N x 1 x H x W.
    """
    import torch
    weight = weight.to(device=device, dtype=torch.float32).view(-1, 1, 1, 1)
    mouth = mouth_weights(discs, height, width, device)
    # `quick_mouth` (a join in a pause, both mouths near rest): the mouth moves from
    # one render to the other over the middle few frames of the fade. A whole switch
    # there shows as a snap, and fading it for as long as the skin shows as ghosted teeth.
    switch = ((weight-.5)*3+.5).clamp(0, 1) if quick_mouth else (weight > .5).float()
    return weight*(1-mouth)+switch*mouth


def gaussian_blur(image, sigma):
    """Separable Gaussian blur of an NCHW float batch, edges mirrored."""
    import torch
    import torch.nn.functional as F
    k=int(sigma*6)|1
    ax=torch.arange(k,dtype=torch.float32,device=image.device)-k//2
    g=torch.exp(-ax**2/(2*sigma*sigma)); g=g/g.sum()
    c=image.shape[1]
    image=F.pad(image,(k//2,k//2,k//2,k//2),mode='reflect')
    image=F.conv2d(image,g.view(1,1,1,k).repeat(c,1,1,1),groups=c)
    return F.conv2d(image,g.view(1,1,k,1).repeat(c,1,1,1),groups=c)


def source_texture_weight(render, source, fine, lower_face, left, top):
    """Where the source's own finest skin texture (under about 2 px) replaces the render's.

    The restorer's fine detail is a different texture from the person's skin and stubble.
    Where the render's local picture agrees with the source (the skin has not moved or
    changed shade) and away from the lips, the source's texture is kept instead. `render`
    and `source` are the pasted region, 0..255 NCHW; `fine` is the fine-texture paste mask.
    """
    import torch
    luma=lambda t: .299*t[:,0:1]+.587*t[:,1:2]+.114*t[:,2:3]
    agree=torch.exp(-((luma(gaussian_blur(render,3.))-luma(gaussian_blur(source,3.))).abs()/10)**2)
    discs=[[d[0]-left,d[1]-top,d[2]] for d in lower_face]
    lips=mouth_weights(discs,render.shape[-2],render.shape[-1],render.device)
    return gaussian_blur((fine*agree*(1-lips)).clamp(0,1),4.)


_HOLD={'shade':None,'gain':None}


def hold_reset():
    """Forget the running shading and contrast of the previous render."""
    _HOLD['shade']=None; _HOLD['gain']=None; _HOLD['centre']=None


def hold_shading(delta, lips, centres=None):
    """Steady the broad shading the render adds to the skin around the mouth.

    The model redraws the cheek folds and chin shading with every mouth shape, so the
    pasted skin can switch between lighter and darker from one frame to the next and the
    face appears to flash. `delta` is the coarse render-minus-source picture (N x 3 x H x W,
    in frame order); over the lips it is kept frame by frame, elsewhere it follows a
    running average over a few frames. The average travels with the face: before each
    frame it is moved by the change in `centres` (the mouth-and-jaw disc centre, frame
    pixels), otherwise it lags behind a moving head and the mouth appears to slip.
    Call hold_reset() before the first batch of a render.
    """
    import os, torch
    import torch.nn.functional as F
    a=float(os.environ.get('TBDUB_SHADING_HOLD_ALPHA','0.75')); out=[]; ema=_HOLD['shade']; last=_HOLD.get('centre')
    h,w=delta.shape[-2:]
    for i in range(delta.shape[0]):
        d=delta[i:i+1]; c=None if centres is None else centres[i]
        if ema is None or ema.shape!=d.shape:
            ema=d.clone()
        else:
            if c is not None and last is not None and (c[0]!=last[0] or c[1]!=last[1]):
                theta=torch.tensor([[[1.,0.,-2*(c[0]-last[0])/w],[0.,1.,-2*(c[1]-last[1])/h]]],device=d.device,dtype=d.dtype)
                ema=F.grid_sample(ema,F.affine_grid(theta,ema.shape,align_corners=False),mode='bilinear',padding_mode='border',align_corners=False)
            ema=a*ema+(1-a)*d
        last=c
        out.append(d*lips[i:i+1]+ema*(1-lips[i:i+1]))
    _HOLD['shade']=ema; _HOLD['centre']=last
    return torch.cat(out)


def hold_gain(gain, valid):
    """Running average of the tone match's contrast gain, so it cannot pump with the mouth."""
    import os, torch
    a=float(os.environ.get('TBDUB_TONE_SMOOTH_ALPHA','0.85')); out=[]; ema=_HOLD['gain']
    for i in range(gain.shape[0]):
        g=gain[i:i+1]
        if bool(valid[i].all()): ema=g.clone() if ema is None or ema.shape!=g.shape else a*ema+(1-a)*g
        out.append(g if ema is None else ema)
    _HOLD['gain']=ema
    return torch.cat(out)
