"""Four independent Wan performances in E5 plate coordinates, before presenter compositing."""
from functools import lru_cache
import numpy as np
import cv2 as cv

def ease(t):
    t=min(1,max(0,t))
    return t*t*(3-2*t)


class Cast:
    def __init__(self):
        self.takes={}
        self.bounds={}

    def load(self,key):
        if key in self.takes:
            return
        cap=cv.VideoCapture(f'v7/wan/p{key}-a.mp4')
        self.bounds[key]=np.loadtxt(f'v7/p{key}.csv',dtype=int)[:,1:]
        self.takes[key]=[]
        for i in range(81):
            ok,f=cap.read()
            assert ok,(key,i)
            x,y,w,h,_=self.bounds[key][i]
            x0,y0=max(0,x-8),max(0,y-8)
            self.takes[key].append((x0,y0,f[y0:y+h+8,x0:x+w+8].copy()))
        cap.release()

    @lru_cache(maxsize=420)
    def sprite(self,key,i,j):
        self.load(key)
        x0,y0,f=self.takes[key][i]
        b,g,r=cv.split(f.astype('f'))
        spill=g-np.maximum(b,r)
        a=np.clip((80-spill)/64,0,1)
        # Despill the edge, then grade each performer consistently for the entire shot.
        im=cv.merge((b,np.minimum(g,.5*(b+r)+8),r))
        im=.68*im+.32*im.mean(axis=2,keepdims=True)
        im=(im-105)*(.73,.80,.76,.72)[j]+(89,77,83,87)[j]
        im=im*np.array([.99,1,1.02],np.float32)
        return np.dstack((im*a[...,None],a)),x0,y0

    @staticmethod
    def shade(out,x,y,size,height):
        if height>size*1.5:return
        radius=int(size*.77)
        x0,x1=max(0,int(x)-radius),min(1920,int(x)+radius)
        y0,y1=max(0,int(y)-32),min(1080,int(y)+32)
        if x0>=x1 or y0>=y1:return
        yy,xx=np.ogrid[y0:y1,x0:x1]
        h=max(0,height/size)
        u=(xx-x)/size
        v=(yy-y)/size
        body=np.exp(-.5*(((u-.04)/(.27+.08*h))**2+(v/(.066+.055*h))**2))
        toes=np.exp(-.5*((u/.115)**2+(v/.024)**2))
        shadow=.25*body*(1-ease(h/1.5))+.34*toes*(1-ease(h/.12))
        patch=out[y0:y1,x0:x1]
        patch[:]=patch*(1-shadow[...,None])

    def draw(self,out,n):
        for j in (2,3,0,1):
            spec=self.sample(j,n)
            if spec is None:continue
            key,i,ax,ay,x,y,k,side,sy,size=spec
            p,x0,y0=self.sprite(key,i,j)
            # Source feet rise within the fixed stage during the first wingbeat.
            lift=self.marks[j][4]
            if n<=lift+2:
                shadow_x=x
                if key==13:
                    bx,_,bw,_,_=self.bounds[key][i]
                    shadow_x=x+side*k*(bx+bw*.5-ax)
                self.shade(out,shadow_x,sy,size,max(0,n-lift+1)**1.6*.24*size)
            # Keep fractional coordinates through resampling. Blur comes from the V4C optics pass.
            tx=x+(x0-ax)*k*side
            ty=y+(y0-ay)*k
            l=max(0,int(min(tx,tx+side*k*p.shape[1]))-2)
            t=max(0,int(ty)-2)
            r=min(out.shape[1],int(max(tx,tx+side*k*p.shape[1]))+3)
            b=min(out.shape[0],int(ty+k*p.shape[0])+3)
            if l>=r or t>=b:continue
            if k<.7:p=cv.GaussianBlur(p,(0,0),.4/k)
            M=np.float32([[side*k,0,tx-l],[0,k,ty-t]])
            z=cv.warpAffine(p,M,(r-l,b-t),flags=cv.INTER_LINEAR)
            # Short shutter over the flight path, without mixing adjacent poses.
            if n>=lift:
                length=min(11,4+1.1*(n-lift))
                kernel=np.zeros((15,15),np.float32)
                tilt=max(.25,1.0-(n-lift)*.035)
                for offset in np.linspace(-length/2,length/2,41):
                    kernel[7-round(offset*tilt),7+side*round(offset)]+=1/41
                z=cv.filter2D(z,-1,kernel,borderType=cv.BORDER_CONSTANT)
            roi=out[t:b,l:r]
            roi[:]=np.clip(roi*(1-z[:,:,3:])+z[:,:,:3]+.5,0,255)

    # Pavement marks in depth order independent of the source framing.
    # x, y, projected feeding length, direction, lift frame, take, first airborne frame
    marks=((715,953,88,-1,236,0,29),
           (967,1020,103,-1,241,1,41),
           (846,819,62,-1,230,3,51),
           (1776,877,76,1,244,0,29))

    def sample(self,j,n):
        X,Y,size,side,lift,key,off=self.marks[j]
        s=size/186
        dt=n-lift
        if dt>38:return None
        # Each cut on the pavement is between matching pecking poses.
        # Keep the alert head raise and push-off in the original Wan take.
        begin=lift-off
        if n<begin:
            seq=[
              [(0,44,5,46),(44,114,13,0),(114,begin,4,0)],
              [(0,84,4,12),(84,begin,5,0)],
              [(0,21,4,60),(21,117,5,0),(117,begin,4,0)],
              [(0,95,4,0),(95,167,13,0),(167,begin,5,0)]][j]
            a,b,p,first=next(z for z in seq if z[0]<=n<z[1])
            i=round(first+(80-first)*(n-a)/(b-a))
            # Camera registration uses the toes of the repeated source pose.
            walkend=(114,0,0,167)[j]
            x=X-side*380*s if n<walkend else X
            if p==13:
                return self.walk(j,i,x,Y,s,side,size)
            return p,i,190,438,x,Y,s,side,Y,size
        i=dt+off
        if dt<=0:
            return key,i,190,438,X,Y,s,side,Y,size
        return self.flight(j,dt)

    def walk(self,j,i,x,y,s,side,size):
        # Horizontal travel is supplied by the generated walk.
        return 13,i,190,438,x,y,s,side,y,size

    def flight(self,j,dt):
        X,Y,size,side,_,key,off=self.marks[j]
        s=size/186
        cut={0:31,1:43,3:53}[key]
        if dt<=cut-off:
            return key,off+dt,190,438,X,Y,s,side,Y,size
        if j==3:
            # The bird at frame right only has a short distance to the edge.
            if dt>5:return None
            return key,off+dt,190,438,X,Y,s,side,Y,size
        return self.airborne(j,dt-(cut-off))

    def airborne(self,j,m):
        X,Y,size,side,_,key,off=self.marks[j]
        s=size/186
        # Each continuation starts at the exact last frame of the matching launch.
        follow=(7,8,9)[j]
        dx,dy=((96,-98),(32,-108),(38,8))[j]
        # Keep the original wing strokes. Move the tracking camera back into
        # plate coordinates, starting from the exact crop used in extend.py.
        cx,cy=((315,315),(312,295),(315,314))[j]
        x=X+side*s*(dx+cx-190)
        y=Y+s*(dy+cy-438)
        vx,acc,vy,decay=((25,.62,33,.59),(30,.69,35,.50),(23,.39,27,.43))[j]
        travel=vx*m+acc*m*m
        rise=vy*m-decay*m*m
        if x-travel < -115:return None
        depth=1/(1+(.014,.016,.008)[j]*m)
        return follow,m,cx,cy,x+side*travel,y-rise,s*depth,side,Y,size
