"""E5 V9 stills. Linear BGR, 1920x1080, 85 percent presenter."""
import torch
import torch.nn.functional as F

def ramp(x):
    t=x.clamp(0,1)
    return t*t*(3-2*t)

def focus(p):
    # Estimated scene geometry, not measured distances. The rail top runs from
    # (0,590) to (784,534), the paving vanishes toward the rear wall.
    x,y,b,g=p.x,p.y,p.plate,p.blur
    wall=ramp((x-748)/18)
    left=1-ramp((x-177)/18)
    brick=torch.maximum(wall,left)
    sky=1-brick
    rail_y=590-.074*x
    rail=ramp((y-rail_y+8)/10)*ramp((rail_y+53-.04*x-y)/9)
    parapet=ramp((y-(727-.198*x)+7)/12)
    for cx,width in [(234,37),(495,23),(619,18),(707,14),(763,11)]:
        support=ramp((width*.5+4-(x-cx).abs())/7)*ramp((y-rail_y)/8)
        rail=torch.maximum(rail,support)
    rail=torch.maximum(rail,parapet)*(1-ramp((x-794)/22))
    canopy=ramp((b[:,2:]-b[:,:1]-.033)/.072)*(1-ramp((y-140)/30))*(1-ramp((x-406)/30))
    sky=sky*(1-g(canopy,2))
    # Interpolate adjacent planes by projected distance. Use the same sky
    # exposure as V8C and preserve highlights in the clouds.
    far=torch.lerp(g(b,2.16),g(b,1.7),ramp((y-472)/70))
    mid=g(b,1.07)
    result=torch.lerp(mid,far,sky)
    near=g(b,.78)
    result=torch.lerp(result,torch.lerp(near,mid,ramp(x/870)),rail)
    floor=ramp((y-745)/300)*ramp((x+1.05*(y-750)-805)/13)
    result=torch.lerp(result,near,floor)
    open_sky=((1240-x)/600).clamp(0,1)
    exposed=.49+.40*open_sky+.2*((y-720)/100).clamp(0,1)
    highlight=1-.75*((p.luma(result)-.58)/.37).clamp(0,1)
    return result*torch.exp2(p.ev*exposed*highlight)

def directional(p,fg,skin,guard,front,fx):
    # Add lateral contrast to the existing daylight, retaining protected detail.
    horizontal=((p.x-1300)/320).clamp(-1,1)
    facing=torch.lerp(horizontal,fx,.45+.40*skin)
    ev=(-.115*front-.285*facing).clamp(-.36,.21)*guard
    warm=fg.new_tensor([-.033,.002,.043]).view(1,3,1,1)
    return fg*torch.exp2(ev)*(1+warm*facing.clamp_min(0)*(1-.65*skin)*guard)

def edges(p,fg,a,skin,hair,bg):
    g=p.blur
    # Estimate fractional coverage from observed foreground and blue backdrop.
    inside=(a>.97).float()
    outside=(a<.02).float()
    wi,wo=g(inside,4),g(outside,4)
    raw=p.raw
    ci=g(inside*raw,4)/wi.clamp_min(.001)
    co=g(outside*raw,4)/wo.clamp_min(.001)
    axis=ci-co
    energy=axis.square().sum(1,keepdim=True)
    alpha=((raw-co)*axis).sum(1,keepdim=True)/energy.clamp_min(.001)
    trust=ramp((torch.minimum(wi,wo)-.035)/.16)*ramp((energy-.012)/.08)
    trust*=ramp((co[:,:1]-co[:,2:]-.08)/.22)
    band=(4*a*(1-a)).clamp(0,1)
    change=(alpha.clamp(0,1)-a).clamp(-.28,.28)
    m=(a+trust*change*(.32+.48*hair)*(1-.8*skin)).clamp(0,1)
    motion=g(p.motion,2).clamp(0,1)
    m=torch.lerp(m,g(m,1.35),motion*.44)
    # Match edge blue to interior fabric/hair, preserving natural navy.
    ref=g(inside*fg,5)/g(inside,5).clamp_min(.001)
    b,gc,r=fg.split(1,dim=1)
    excess=(b-.5*(gc+r)-(ref[:,:1]-ref[:,1:].mean(1,keepdim=True))).clamp(0,.045)
    b=b-.76*excess*(1-g(a,6)).clamp(0,1)*(1-skin)
    f=torch.cat([b.clamp_min(0),gc,r],dim=1)
    dx=torch.gradient(g(m,3),dim=-1)[0]
    left=(dx*8).clamp(0,1)
    wrap=(.012+.063*left)*(1-.65*skin)*(.48*band+.52*(1-g(m,4)))
    return torch.lerp(f,g(bg,6),wrap),m

def camera(p,rgb,a,skin):
    # Modest shared local contrast compression and highlight shoulder.
    y=p.luma(rgb)
    base=p.blur(y,5)
    knit=ramp((p.y-510)/130)*(1-ramp((y-.15)/.18))*a*(1-skin)
    lifted=.009*(1-ramp(y/.23))+.014*knit
    shoulder=.029*ramp((y-.66)/.34)
    radius=((p.x-960)/1150)**2+((p.y-540)/900)**2
    return (rgb+lifted-shoulder-.085*(y-base))*(1-.037*radius.square())

def shift(t,dx):
    return F.pad(t[...,:-dx],(dx,0))

def stills(p,presenter,matte,skin,hair,guard,front,fx,bg,grain,amp,face):
    focused=focus(p)
    light=directional(p,presenter,skin,guard,front,fx)
    for name in ('V9A','V9B','V9C','V9D','V9E'):
        combined=name=='V9E'
        plate=focused if combined or name=='V9A' else bg
        fg=light if combined or name=='V9B' else presenter
        a=matte
        if combined or name=='V9C':
            sample=torch.roll(plate,-36,-1) if combined else plate
            fg,a=edges(p,fg,a,skin,hair,sample)
        f,s=face,skin
        if combined:
            fg,a,f,s=[shift(z,36) for z in (fg,a,f,s)]
        mix=torch.lerp(plate,fg,a)
        rgb=p.encode(torch.lerp(mix,p.blur(mix,.84),.32))
        if combined or name=='V9D':
            rgb=camera(p,rgb,a,s)
        texture=grain*amp*(.75-.22*(p.luma(rgb)-.5).abs())
        coverage=p.blur(f,4).clamp(0,1)*a
        yield name,rgb+texture*(1-.5*coverage)
