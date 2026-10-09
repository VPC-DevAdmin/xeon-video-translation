"""Source-relative CUDA temporal diagnostics; never a perceptual quality gate.

No image blending or smoothing. Low motion alone is not rewarded. The source
and generated crops must already be geometrically aligned. Review flagged
frames with source motion and driving audio before choosing a rerender.
"""

def temporal_audit(generated, reference, first=0, last=None, fps=25):
    import torch
    import torch.nn.functional as F
    if generated.shape != reference.shape or generated.ndim != 4 or generated.shape[1] != 3:
        raise ValueError('Expected aligned TCHW RGB crops')
    if generated.device != reference.device:
        raise ValueError('Crops must be on the same device')
    last = len(generated) if last is None else last
    if not 0 <= first < last <= len(generated):
        raise ValueError('Invalid diagnostic core')
    # Lower central face proxy. This is not a segmented mouth mask.
    h,w = generated.shape[-2:]
    def small(value):
        return F.interpolate(value.float()[:,:,int(h*.45):int(h*.85),int(w*.25):int(w*.75)],
                             (64,64),mode='bilinear',align_corners=False)
    g,r = small(generated),small(reference)
    gd=(g[1:]-g[:-1]).abs().mean((1,2,3))
    rd=(r[1:]-r[:-1]).abs().mean((1,2,3))
    # Include the preceding frame at an exported core boundary.
    lo=max(0,first-1);hi=max(lo,last-1)
    indices=torch.arange(lo,hi,device=g.device)+1
    excess=(gd[lo:hi]-rd[lo:hi])
    suspected=(excess>2.) & (gd[lo:hi]>1.8*rd[lo:hi].clamp_min(.25))
    return {'kind':'lower-face pixel discontinuity proxy', 'units':'mean RGB difference / 255',
            'perceptual_rating':False, 'automatic_selection':False,
            'first_frame':first,'last_frame_exclusive':last,
            'source_max_delta':float(rd[lo:hi].max()) if hi>lo else 0.,
            'generated_max_delta':float(gd[lo:hi].max()) if hi>lo else 0.,
            'review_frames':indices[suspected].cpu().tolist(),
            'review_seconds':(indices[suspected].float()/fps).cpu().tolist(),
            'source_motion_mean':float(rd[lo:hi].mean()) if hi>lo else 0.,
            'generated_motion_mean':float(gd[lo:hi].mean()) if hi>lo else 0.}


def appearance_audit(generated, reference, first, last):
    """CUDA texture/identity proxies. Flag review; never claim human realism.

    The chin region can include facial hair. Source texture may change with
    light/head pose, so the aligned source remains the comparison baseline.
    These regions do not provide a learned beard mask or identity embedding.
    """
    import torch
    import torch.nn.functional as F
    g, r = generated[first:last].float(), reference[first:last].float()
    h, w = g.shape[-2:]
    chin = (slice(None), slice(None), slice(int(.80*h), int(.96*h)), slice(int(.25*w), int(.75*w)))
    def detail(value):
        gray = value.mean(1, keepdim=True)
        return (gray-F.avg_pool2d(gray, 3, 1, 1)).abs().mean((1,2,3))
    source_detail, generated_detail = detail(r[chin]), detail(g[chin])
    ratio = generated_detail / source_detail.clamp_min(.1)
    loss = (source_detail > 1.5) & (ratio < .55)
    # Upper face is outside the generated mouth. Large changes warrant review.
    upper_delta = (g[:,:,:int(.40*h)]-r[:,:,:int(.40*h)]).abs().mean((1,2,3))
    identity_review = upper_delta > 20
    return {"kind": "source-relative chin texture and upper-face proxies", "perceptual_rating": False,
            "chin_texture_review_frames": (torch.nonzero(loss).flatten()+first).cpu().tolist(),
            "upper_face_review_frames": (torch.nonzero(identity_review).flatten()+first).cpu().tolist(),
            "chin_texture_ratio_median": float(ratio.median()),
            "upper_face_delta_mean": float(upper_delta.mean()),
            "learned_beard_mask": False, "learned_identity_check": False}
