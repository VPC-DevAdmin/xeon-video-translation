"""E5 V11. Downstream of the approved V9 relight, pre-encode and pre-weather."""
import os
import cv2
import torch
import look
import revised
from look import ramp, shift

def terrace(p, plate):
    # V10A geometry in display space. Only modulate the extra fill with weather.
    x,y=p.x,p.y
    def band(t,l,r,fade):
        return ramp((t-l)/fade)*ramp((r-t)/fade)
    top=band(y+.20*x,711,795,16)*ramp((820-x)/50)
    sills=band(y+.004*x,522,566,11)*(band(x,934,1230,22)+band(x,1410,1744,22))
    windows=band(y,158,548,24)*(band(x,974,1207,20)+band(x,1440,1701,20))
    wall=band(x,766,1840,65)*band(y,8,763,120)*(1-windows)
    floor=ramp((y-710)/110)*ramp((x+(y-760)*1.05-817)/45)
    ev=torch.maximum(.063*wall+.117*floor,.175*torch.maximum(top,sills))
    return plate*torch.exp2(ev*(1+.9*p.ev)*(1-ramp((p.luma(plate)-.45)/.35)))

def london(p,clean,light,fx,ny,skin):
    # Median samples from the clean V8B plate. Reject transient birds/leaves.
    patches=[p.plate[:,:,32:146,425:685],p.plate[:,:,235:490,880:950],
             p.plate[:,:,864:1030,1140:1400]]
    sample=torch.stack([q.flatten(2).median(2).values.unsqueeze(-1).unsqueeze(-1) for q in patches])
    p.local=torch.lerp(getattr(p,'local',sample),sample,.025)
    sky,brick,floor=p.local.unbind()
    def chroma(v):
        return (v/p.luma(v).clamp_min(.01)-1).clamp(-.42,.42)
    up=(.50+.45*ny-.17*fx).clamp(0,1)
    right=(.5+.5*fx).clamp(0,1)
    # One directional term replaces the stacked clothing gains. Maintain open-side
    # exposure using a fixed normal, preserve V9E skin, badge and light accessories.
    tint=.34*up*chroma(sky)+.21*right*chroma(brick)+.12*(1-up)*chroma(floor)
    gain=torch.exp2(.20+.19*up-.10*right+p.ev*(.73-.12*fx))
    cloth=ramp((p.y-485)/100)*(1-ramp((p.luma(clean)-.06)/.15))*(1-skin)
    return torch.lerp(light,clean*gain*(1+tint),cloth)

def textile(p,rgb,out,alpha,skin):
    # Restore contact contrast on dark fabric only. Limit source contribution
    # in the moving badge area and on bright lettering or lanyard pixels.
    y=p.luma(rgb)
    knit=ramp((p.y-510)/130)*(1-ramp((y-.15)/.18))*alpha*(1-skin)
    opaque=ramp((alpha-.97)/.03)
    notbadge=1-ramp((p.y-755)/70)*ramp((165-(p.x-1340).abs())/36)
    body=knit*opaque*notbadge
    src=p.luma(shift(p.raw,36))
    band=lambda v:p.blur(v,1)-p.blur(v,4)
    original,now=band(src),band(y)
    missing=(original-now).clamp(-.0235,.0235)
    reliable=ramp((.12-(src-y).abs())/.065)*(original*now>0).float()
    residual=.50*missing*reliable
    # Remove additional lift, ease the local contrast compression.
    return out+body*(-.014+.045*(y-p.blur(y,5))+residual)

def save(name,t):
    arr=(t[0].permute(1,2,0).clamp(0,1)*255).round().byte().cpu().numpy()
    assert cv2.imwrite("check/"+name+".png",arr)

def render(p,presenter,matte,skin,hair,guard,front,fx,grain,amp,face,clean,ny):
    keys=p.outputs
    options={k:(os.environ['COMBINE'] if k=='V11E' else k[-1]) for k in keys}
    assert all(v and set(v)<=set('ABCD') for v in options.values())
    enabled=''.join(options.values())
    plate=look.focus(p)
    near=revised.focus(p) if 'A' in enabled else plate
    light=look.directional(p,presenter,skin,guard,front,fx)
    if 'D' in enabled:
        side=london(p,clean,light,fx,ny,skin)
    f,s=shift(face,36),shift(skin,36)
    protected=shift(p.protect,36)
    lock=torch.maximum(protected,ramp(s/.05))
    p.locked=(lock[0,0]>.99999).cpu().numpy()
    blend=1-ramp((p.blur(lock,2)+lock)*1.1)
    for key,flags in [('V9E',''),*options.items()]:
        bg=near if 'A' in flags else plate
        if 'D' in flags:
            bg=terrace(p,bg)
        edge=revised.edges if 'C' in flags else look.edges
        fg,a=edge(p,side if 'D' in flags else light,matte,skin,hair,torch.roll(bg,-36,-1))
        fg,m=shift(fg,36),shift(a,36)
        mix=torch.lerp(bg,fg,m)
        rgb=p.encode(torch.lerp(mix,p.blur(mix,.84),.16 if 'A' in flags else .32))
        out=look.camera(p,rgb,m,s)
        if 'B' in flags:
            out=textile(p,rgb,out,m,s)
        texture=grain*amp*(.75-.22*(p.luma(out)-.5).abs())
        result=out+texture*(1-.5*p.blur(f,4).clamp(0,1)*m)
        if key=='V9E':
            base=result
        else:
            result=torch.lerp(base,result,blend)
        if p.index in (120,311,400,668) and key!='V9E':
            stem=f"{key}-{p.index}"
            save('pregrain-'+stem,out)
            if 'C' in flags:
                save('matte-'+stem,m)
                save('upstream-'+stem,shift(p.initial,36))
                assert cv2.imwrite('check/raw-'+stem+'.png',p.first)
                for n,b in [('black',0.),('gray',.18),('white',.95)]:
                    save(n+'-'+stem,p.encode(fg*m+(1-m)*b))
            if 'D' in flags:
                save('gain-'+stem,.5*side/light.clamp_min(.002))
        yield key,result
