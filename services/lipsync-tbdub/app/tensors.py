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


def stable_color_parameters(generated,reference):
    """Fit cheek-region color and stabilize parameters, never video frames."""
    import torch
    import torch.nn.functional as F
    gen=rgb_to_lab(F.interpolate(generated.float()/255,(128,128),mode='area'))
    ref=rgb_to_lab(F.interpolate(reference.float()/255,(128,128),mode='area'))
    def cheeks(value):
        return torch.cat([value[:,:,48:77,23:49].flatten(2),value[:,:,48:77,79:105].flatten(2)],dim=2)
    rgb=F.interpolate(reference.float()/255,(128,128),mode='area')
    maximum,channel=rgb.max(1);minimum=rgb.min(1).values;delta=maximum-minimum
    hue=torch.where(channel==0,(rgb[:,1]-rgb[:,2])/delta.clamp_min(1e-6),
        torch.where(channel==1,2+(rgb[:,2]-rgb[:,0])/delta.clamp_min(1e-6),
                    4+(rgb[:,0]-rgb[:,1])/delta.clamp_min(1e-6)))*60
    hue=hue.remainder(360);saturation=delta/maximum.clamp_min(1e-6)
    skin=((hue<55)|(hue>345))&(saturation>.08)&(saturation<.75)&(maximum>.12)&(maximum<.95)
    # A profile can put a cheek proxy over black background or a white shirt.
    # Exclude those pixels instead of fitting their color to the face.
    weights=cheeks(skin[:,None].float());coverage=weights.sum(-1,keepdim=True)
    g,r=cheeks(gen),cheeks(ref)
    gm=(g*weights).sum(-1)/coverage.squeeze(-1).clamp_min(1)
    rm=(r*weights).sum(-1)/coverage.squeeze(-1).clamp_min(1)
    gs=((g-gm[:,:,None]).square()*weights).sum(-1).div(coverage.squeeze(-1).clamp_min(1)).sqrt()
    rs=((r-rm[:,:,None]).square()*weights).sum(-1).div(coverage.squeeze(-1).clamp_min(1)).sqrt()
    gain=(rs/gs.clamp_min(.5)).clamp(.92,1.08)
    bias=rm-gm*gain
    limits=bias.new_tensor([4.,3.,3.]);bias=torch.maximum(torch.minimum(bias,limits),-limits)
    reliable=coverage.squeeze(-1)>=80
    gain=torch.where(reliable,gain,torch.ones_like(gain));bias=torch.where(reliable,bias,torch.zeros_like(bias))
    # Preserve abrupt real exposure changes instead of smearing across them.
    smooth_gain=[];smooth_bias=[]
    for i in range(len(gain)):
        left,right=max(0,i-2),min(len(gain),i+3)
        close=(rm[left:right,0]-rm[i,0]).abs()<4
        smooth_gain.append(gain[left:right][close].median(0).values)
        smooth_bias.append(bias[left:right][close].median(0).values)
    return torch.stack(smooth_gain)[:,:,None,None],torch.stack(smooth_bias)[:,:,None,None]


def apply_color_parameters(generated,parameters):
    gain,bias=parameters
    return lab_to_rgb(rgb_to_lab(generated)*gain+bias)


def composite_tracked(source,generated,rois,face_masks=None,source_support=None):
    import torch
    if len(source)!=len(rois):raise ValueError('Missing frame crop metadata')
    return torch.cat([composite(source[i:i+1],generated[i:i+1],roi,
        face_mask=None if face_masks is None else face_masks[i:i+1],
        source_support=None if source_support is None else source_support[i:i+1]) for i,roi in enumerate(rois)])


def composite(source, generated, roi, feather=24,face_mask=None,source_support=None):
    import torch
    import torch.nn.functional as F
    x,y,size=roi
    if source.ndim!=4 or generated.ndim!=4 or source.shape[1]!=3 or generated.shape[1]!=3 or source.shape[0]!=generated.shape[0] or source.device!=generated.device:
        raise ValueError('Expected matching NCHW RGB batches on the same device')
    if min(x,y)<0 or size<2 or x+size>source.shape[-1] or y+size>source.shape[-2] or not 0<feather<size/2:
        raise ValueError('Invalid square crop or feather')
    ramp=torch.arange(size,device=source.device,dtype=torch.float32)
    ramp=torch.minimum(ramp,size-1-ramp).div(feather).clamp(0,1)
    mask=torch.minimum(ramp[:,None],ramp[None,:])[None,None]
    if face_mask is not None:
        if (source_support is None or face_mask.shape != source_support.shape or face_mask.ndim != 4
            or face_mask.shape[:2] != (len(source),1) or face_mask.device != source.device
            or source_support.device != source.device):
            raise ValueError('Expected face alpha and hard source support on the same device')
        mask=mask*F.interpolate(face_mask.float(),(size,size),mode='bilinear',align_corners=False).clamp(0,1)
        # Nearest hard support prevents interpolation from leaking into background.
        support=F.interpolate(source_support.float(),(size,size),mode='nearest')>0
        mask=mask*support
    resized=F.interpolate(generated.float(),size=(size,size),mode='bilinear',align_corners=False,antialias=True)
    output=source.clone()
    region=source[:,:,y:y+size,x:x+size].float()
    output[:,:,y:y+size,x:x+size]=(resized*mask+region*(1-mask)).round().clamp(0,255).to(source.dtype)
    return output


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
    if min(x, y) < 0 or size < 2 or x + size > source.shape[-1] or y + size > source.shape[-2]:
        raise ValueError('Patch crop is outside the video')
    result = source.clone()
    result[:, :, y:y+size, x:x+size] = patch[:, :, y:y+size, x:x+size]
    return result
