"""London V10, linear BGR. All changes branch from the same V9E buffers."""
import torch
import torch.nn.functional as F
from look import focus, directional, edges, camera, shift, ramp

def terrace(p, bg):
    x,y=p.x,p.y
    def band(t,l,r,fade):
        return ramp((t-l)/fade)*ramp((r-t)/fade)
    # Perspective of the parapet and two horizontal window sills in this shot.
    top=band(y+.20*x,711,795,16)*ramp((820-x)/50)
    sills=band(y+.004*x,522,566,11)*(
        band(x,934,1230,22)+band(x,1410,1744,22))
    windows=band(y,158,548,24)*(band(x,974,1207,20)+band(x,1440,1701,20))
    wall=band(x,766,1840,65)*band(y,8,763,120)*(1-windows)
    floor=ramp((y-710)/110)*ramp((x+(y-760)*1.05-817)/45)
    ev=torch.maximum(.063*wall+.117*floor,.175*torch.maximum(top,sills))
    return bg*torch.exp2(ev*(1+.9*p.ev)*(1-ramp((p.luma(bg)-.45)/.35)))

def clothing(p,fg,ny,fx,skin):
    # Work in source coordinates. Exclude center badge, bright straps and watches.
    x,y=p.x,p.y
    b,g,r=fg.split(1,1)
    lateral=ramp(((x-1300).abs()-117)/65)
    navy=ramp((b-r+.001)/.009)*(1-ramp((p.luma(fg)-.043)/.052))
    sleeve=ramp((y-484)/88)*lateral*(1-ramp((y-768)/75))
    knit=sleeve*navy*(1-ramp(skin/.08))
    sky=(.56+.37*ny-.24*fx).clamp(0,1)*(1-ramp((y-540)/234))
    wall=(.25+.69*fx).clamp(0,1)
    floor=ramp((y-659)/115)*(.63-.32*ny).clamp(0,1)
    def tint(values):
        return fg.new_tensor(values).view(1,3,1,1)
    ev=sky*tint([.10,.084,.065])+wall*tint([.029,.059,.10])+floor*tint([.055,.07,.077])
    return fg*torch.exp2(knit*ev.clamp(0,.10))

def exposure(p,fg,a,plate,skin):
    mix=torch.lerp(plate,fg,a)
    if p.confidence is None:
        return mix,a
    # Integrate premultiplied foreground and coverage together, keeping masonry fixed.
    v=p.velocity
    speed=v.norm(dim=1,keepdim=True)
    band=(4*p.blur(a,2)*(1-p.blur(a,2))).clamp(0,1)
    mask=band*ramp((p.y-505)/48)*ramp(((p.x-1300).abs()-200)/46)
    mask*=ramp((speed-1.3)/3)*ramp((p.confidence-.14)/.45)*(1-ramp(skin/.08))
    # 180-degree target minus an estimated 90-degree source exposure in quadrature.
    half=(.25**2-.125**2)**.5
    delta=v*half*(13/speed.clamp_min(13))
    center=torch.cat([p.x,p.y],1)
    scale=v.new_tensor([1919,1079]).view(1,2,1,1)
    rgba=torch.cat([fg*a,a],1)
    total=rgba
    for offset in [-.8,-.4,.4,.8]:
        grid=((center+offset*delta)*2/scale-1).permute(0,2,3,1)
        total=total+F.grid_sample(rgba,grid,padding_mode='border',align_corners=True)
    color,alpha=(total/5).split([3,1],1)
    return torch.lerp(mix,color+(1-alpha)*plate,mask),torch.lerp(a,alpha,mask)

def render(p,ny,presenter,matte,skin,hair,guard,front,fx,bg,grain,amp,face):
    plate=focus(p)
    lit=directional(p,presenter,skin,guard,front,fx)
    sample=torch.roll(plate,-36,-1)
    fg,a=edges(p,lit,matte,skin,hair,sample)
    s,f,m,subject=[shift(t,36) for t in (skin,face,a,fg)]
    def finish(mix,alpha):
        rgb=p.encode(torch.lerp(mix,p.blur(mix,.84),.32))
        rgb=camera(p,rgb,alpha,s)
        texture=grain*amp*(.75-.22*(p.luma(rgb)-.5).abs())
        return rgb+texture*(1-.5*p.blur(f,4).clamp(0,1)*alpha)
    baseline=finish(torch.lerp(plate,subject,m),m)
    yield 'V9E',baseline
    # Lock protected pixels after optics to prevent filter bleed into skin.
    protect=(s>.015)|(f>.01)
    yield 'V10A',torch.where(protect,baseline,finish(torch.lerp(terrace(p,plate),subject,m),m))
    cloth=shift(clothing(p,fg,ny,fx,skin),36)
    yield 'V10B',torch.where(protect,baseline,finish(torch.lerp(plate,cloth,m),m))
    mix,alpha=exposure(p,fg,a,sample,skin)
    result=finish(torch.cat([plate[...,:36],mix[...,:-36]],3),shift(alpha,36))
    yield 'V10C',torch.where(protect,baseline,result)
