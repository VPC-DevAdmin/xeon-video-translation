"""Strong independent looks on the exact V11E signal, before shared weather gain."""
import torch
import torch.nn.functional as F
from look import shift, ramp

def cloth(p,source,m):
    # Inset the matte so source-detail transfer cannot carry the booth boundary.
    g=p.blur
    inner=ramp((g(m,3)-.972)/.027)
    b,green,r=g(source,2).split(1,1)
    skin_like=ramp((r-green-.011)/.055)*ramp((r-b)/.065)
    return inner*ramp((p.y-468)/72)*(1-skin_like)

def original_detail(p,source,y):
    # Restore all of the original luma residual instead of V11B's partial band,
    # plus a broad local contrast increase. Limit overshoot against local extrema.
    g=p.blur
    a=g(source,1.1)
    low=g(source,5)
    high=source-a
    middle=a-low
    target=high*1.32+middle*1.22
    replacement=target-(y-g(y,5))
    return replacement.clamp(-.098,.098)

def tracked(p,src):
    g=p.blur
    detail=src-g(src,2.3)
    if p.index:
        history=F.grid_sample(p.last_band,p.backgrid,align_corners=True,padding_mode='border')
        trust=p.conf*ramp((.075-(history-detail).abs())/.055)
        # Only reinforce detail whose sign agrees across the two observations.
        weight=trust*ramp((history*detail)/.00017)
        enhanced=detail+.95*weight*torch.lerp(detail,history,.28)
    else:
        enhanced=detail
    p.last_band=detail
    return shift(enhanced,36)

def contrast(p,y,m):
    # Broad S-curve with restrained black floor, softer shoulders and stronger
    # architecture relief. Avoid dark halos along the presenter boundary.
    g=p.blur
    broad=g(y,10)
    near=g(y,1.35)
    bg=1-g(m,4)
    uniform=1-(4*bg*(1-bg)).clamp(0,1)
    mid=4*y*(1-y)
    curve=.058*torch.tanh((y-.285)*6)*mid
    curve+=.037*ramp((y-.43)/.27)*(1-ramp((y-.74)/.22))
    local=(.36*(near-broad)+.39*(y-near)).clamp(-.072,.072)
    # Stronger interior fabric and paving variation, avoiding crushed blacks.
    return (curve + uniform*local)*(.55+.45*bg)*ramp(y/.115)*(1-ramp((y-.78)/.20))

def relight(p,y,src,face,features,m,s):
    g=p.blur
    cx,cy=map(float,p.face_xy)
    x=((p.x-cx-36)/100).clamp(-1,1)
    h=((p.y-cy)/130).clamp(-1,1)
    # Soft key from upper camera left. Restore broad source modeling and add
    # contrast to existing creases, never generate skin, teeth or catchlights.
    raw=g(src,1)
    broad=g(y,11)
    slow=g(y,25)
    key=(.29-.22*x-.16*h).clamp(-.11,.59)
    change=broad*(torch.exp2(key/2.2)-1)
    form=.36*(broad-slow)+.43*(g(src,4)-g(src,14))
    micro=.50*(raw-g(src,4))+.42*(src-raw)
    delta=(change+form.clamp(-.044,.044)+micro.clamp(-.028,.028)).clamp(-.078,.147)
    # Expand over forehead skin, avoid hair and background. Feature interiors
    # remain pixel-locked, feather the gain as it approaches their boundaries.
    soft=g(face,10)
    area=torch.maximum(soft,s*ramp((p.y-230)/65)*(1-ramp((p.y-468)/100)))
    support=ramp(area/.86)*ramp((m-.93)/.07)*ramp((broad-.135)/.20)
    support*=1-ramp((p.y-480)/88)
    safe=(1-features)*(1-ramp(g(features,6)*1.32))
    return delta*support*safe

def trials(p,base,clean,m,lock,face,s):
    y=p.luma(clean)
    source=shift(p.raw,36)
    src=p.luma(source)
    area=cloth(p,source,m)
    features=shift(p.features,36)
    fixed=torch.maximum(features,(p.y>=568).float())
    p.hardlock=(fixed[0,0]>.5).cpu().numpy()
    common=1-ramp((p.blur(lock,2)+lock)*1.1)
    for k in p.outputs:
        if k=='V12A':
            delta=area*original_detail(p,src,y)
        elif k=='V12B':
            band=tracked(p,p.luma(p.raw))
            restore=(band-(y-p.blur(y,2.3))).clamp(-.066,.066)
            delta=area*restore-.82*(base-clean)
        elif k=='V12C':
            delta=contrast(p,y,m)
        elif k=='V12D':
            delta=relight(p,y,src,face,features,m,s)
        else:
            raise ValueError(k)
        if k!='V12D':
            delta=delta*common
        yield k,base+delta
