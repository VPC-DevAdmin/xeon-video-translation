"""E5 V8 weather in seconds and 1920x1080 plate coordinates."""
import numpy as np
from math import sin,cos,pi,exp
import cv2 as cv
import sys
sys.path[:0]=['.','r2','v5','v7b']
import scene as e
from importlib.util import module_from_spec, spec_from_file_location
spec=spec_from_file_location('climb','v7b/actors.py')
climb=module_from_spec(spec)
spec.loader.exec_module(climb)
Cast=climb.Cast
assert Cast.marks[3][4]==244 and Cast().sample(0,275) is None

# Gust peak, duration scale, force. Sheltered leaves see a delayed, weaker pulse.
events=[(1.25,.56,.39),(5.9,.75,.58),(12.6,.81,.49),(17.35,.64,.62),
        (20.55,1.22,1.),(25.85,.72,.58),(28.8,.52,.32)]
def ease(x):
    v=min(1,max(0,x))
    return v*v*(3-2*v)
def wind(t):
    return sum(a*exp(-.5*((t-u)/w)**2) for u,w,a in events)
time=np.arange(750)/25
phase=np.cumsum([.31+.94*wind(t) for t in time])/25
def daylight(t):
    # Relative stops, with smooth derivatives at the breaks in cloud cover.
    return -.067*ease(t/6)+.14*ease((t-6)/7)-.165*ease((t-13)/7)+.205*ease((t-20)/8)-.025*ease((t-28)/4)

# x,y,scale,yaw,mobility. Leave small clusters sheltered at the wall.
extra=[(787,826,.46,-59,1),(800,831,.62,16,7),(802,845,.55,55,2),
       (751,875,.65,-17,0),(763,881,.46,69,2),(692,965,.68,89,1),
       (699,977,.76,43,4),(791,1046,1.03,62,24),(901,982,.88,-52,19),
       (1712,947,.68,77,3),(1819,866,.58,-24,1),(1854,1002,.85,18,14),
       (733,918,.92,-12,0)]
# Feather the signed source patch outside the actual leaf to suppress copied paving.
yy,xx=np.mgrid[:67,:130]
matte=np.clip((21-abs(xx-42))/6,0,1)*np.clip((13-abs(yy-30))/6,0,1)
texture=(e.delta*matte[...,None]).astype('f')
def leaf(out,j,x,y,k,angle,turn=0,height=0):
    a=np.deg2rad(angle)
    tilt=max(.21,abs(cos(turn)))
    size=k*(.94+.06*sin(j*4))
    A=size*np.array([[cos(a),-sin(a)*tilt/.46],[sin(a)*.46,cos(a)*tilt]])
    ix,iy=round(x),round(y)
    mx=np.array([42+x-ix,30+y-iy-height])
    M=np.column_stack((A,mx-A@[42.,30.]))
    # A raised leaf casts a softer shadow separated from the blade.
    source=texture
    if height>0:
        source=texture.copy()
        source[32:]*=1-min(1,height/5)
    d=cv.warpAffine(source,M,(84,60),flags=cv.INTER_LINEAR)
    if height>0:
        d-= (34*min(1,height/6)*np.exp(-.5*(((xx[:60,:84]-43)/10)**2+((yy[:60,:84]-31)/3)**2)))[...,None]
    d*=np.array([.88+.14*sin(3*j),.81+.13*cos(j*4),.83+.12*sin(j)],dtype='f')
    l,r=max(0,ix-42),min(1920,ix+42)
    u,b=max(0,iy-30),min(1080,iy+30)
    if l>=r or u>=b:return
    roi=out[u:b,l:r]
    roi[:]=np.clip(roi+d[u-iy+30:b-iy+30,l-ix+42:r-ix+42]+.5,0,255)

def scatter(out,t,more):
    out[e.area]=e.clean
    out[855:892,1715:1771]=e.floor[855:892,1715:1771]
    for j,(x,y,k,ang,d) in enumerate(e.leaves+(extra if more else [])):
        delay=(x-520)*.00066+.17*sin(2*j)
        q=t-delay
        force=wind(q)
        movement=sum(max(0,strength-.28)*ease((q-peak+.65*w)/(1.47*w)) for peak,w,strength in events)
        sign=(-1)**j
        dx=d*movement*(.68+.22*sin(2*j))
        dy=sign*dx*.115
        twist=sign*(movement*min(64,1.7*d)+force*min(14,d)*sin(q*9+j))
        roll=force*min(.9,d*.042)*sin(j+q*6)
        height=0
        if more:
            # Discrete local downwash marks, displaced away from three takeoffs.
            for idx,at,travel in [(5,9.44,25),(18,9.64,36),(9,9.76,22)]:
                if j==idx:
                    u=ease((t-at)/.45)
                    dx+=travel*u
                    dy+=sign*9*u
                    twist+=sign*86*u
                    height+=6*sin(pi*u)
            if j==len(e.leaves)+len(extra)-1:
                # Follow the exposed strip of pavement through the presenter matte.
                u=ease((t-19.04)/3.88)
                dx=1050*u
                dy=28*u+12*sin(2*pi*u)
                twist+=450*u
                roll=18*pi*u
                height=sin(pi*u)*(5+12*abs(sin(roll)))
        leaf(out,j,x+dx,y+dy,k,ang+twist,roll,height)

cars=e.cars
def road(out,t):
    # Populate the approaches too so there is traffic throughout the longer shot.
    for lane,origins,speed in [(0,[264,316,362,413,472,538,586,675,735,781,854,927,1002,1084,1140,1215,1280,1350],-23),(1,[-80,-18,77,163,220,252,331,392,445,510,571,-154,-225,-289,-362,-438,-500],26)]:
        for j,start in enumerate(origins):
            x=start+speed*t
            if x<=333 or x>=570:continue
            car=cars[(0,3,0,0)[j%4] if not lane else (1,2,2,1,2)[j%5]]
            h,w=car.shape[:2]
            y=549.5-.026*(x-360)-h-lane
            xx,yy=int(x),int(y)
            f=cv.warpAffine(car,np.float32([[1,0,x-xx],[0,1,y-yy]]),(w+1,h+1))
            px=np.arange(xx,xx+w+1)
            visible=(px>=357)&(px<568)
            roi=out[yy:yy+h+1,xx:xx+w+1]
            roi[:,visible]=np.clip(roi[:,visible]*(1-f[:,visible,3:])+f[:,visible,:3]+.5,0,255)

def plates():
    sky,branch,river,_,_=e.prepare()
    flock=Cast()
    for n,t in enumerate(time):
        base=e.base.copy()
        # Recycle the traffic origins beyond the bridge rather than reversing travel.
        road(base,t)
        sky(base,min(4.985,(t if t<=15 else 30-t)/3))
        q=t%4.45
        river(base,q+.5)
        if q<.5:
            patch=e.region('river')
            first=base[patch].copy()
            base[patch]=e.base[patch]
            river(base,q+4.45)
            w=ease(q/.5)
            base[patch]=cv.addWeighted(first,w,base[patch],1-w,0)
        control=base.copy()
        branch(control,e.weather(t))
        e.group(control,t)
        # Drive the original Wan branch footage with a variable speed clock.
        branch(base,2.49-2.46*cos(phase[n]))
        a=base.copy()
        scatter(a,t,False)
        scatter(base,t,True)
        if n<280:
            for f in (control,a,base):flock.draw(f,n)
        yield control,a,base

if __name__=='__main__':
    import subprocess as sp
    writers=[sp.Popen(f'ffmpeg -v error -y -f rawvideo -pix_fmt bgr24 -s 1920x1080 -r 25 -i - -c:v libx264 -crf 12 -threads 4 -pix_fmt yuv420p -preset fast v8/{name}.mp4'.split(),stdin=sp.PIPE) for name in ['V7b','V8A','V8B']]
    for i,frames in enumerate(plates()):
        for w,f in zip(writers,frames):w.stdin.write(f.tobytes())
        if i%125==0:print(i,flush=True)
    for w in writers:w.stdin.close()
    assert all(w.wait()==0 for w in writers)
    gain=np.interp(np.minimum(time,30-time)/3,np.arange(125)/25,np.loadtxt('r2/gain.csv',delimiter=',')[:,2])
    np.savetxt('v8/weather.csv',np.c_[time,gain,list(map(daylight,time)),list(map(wind,time))],delimiter=',')
