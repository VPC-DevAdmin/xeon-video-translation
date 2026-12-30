"""Render keyed Wan takes. Each landing uses one uninterrupted sequence."""
from functools import lru_cache
import cv2 as cv
import numpy as np

def ease(x):
    t=np.clip(x,0,1)
    return t*t*(3-2*t)

class Cast:
    def __init__(self):
        self.takes={}
    @lru_cache(maxsize=620)
    def extract(self,k,i,j):
        if k not in self.takes:
            path=('v6' if k.startswith('t') else 'v5')+'/wan/'+k+'-a.mp4'
            cap=cv.VideoCapture(path)
            self.takes[k]=[cap.read()[1] for _ in range(81)]
            assert all(f is not None for f in self.takes[k]),path
            cap.release()
        f=self.takes[k][i]
        b,g,r=cv.split(f.astype('f'))
        spill=g-np.maximum(b,r)
        mask=(spill<45).astype('uint8')
        stats=cv.connectedComponentsWithStats(mask)[2][1:]
        x,y,w,h,_=max(stats,key=lambda s:s[4])
        # The tail can pass behind the keyed perch while the bird grips it.
        behind=k=='t5' and 13<=i<=21
        if behind:
            x,y,w,h=300,240,315,302
        x0,y0=max(0,x-6),max(0,y-6)
        sl=np.s_[y0:y+h+6,x0:x+w+6]
        a=np.clip((72-spill[sl])/55,0,1)
        if behind:
            # London parapet and handrail occlude the tail below the source bar.
            a[max(0,455-y0):]=0
        b,g,r=b[sl],g[sl],r[sl]
        c=cv.merge((b,np.minimum(g,.5*(b+r)+9),r))
        c=.55*c+.45*c.mean(2,keepdims=True)
        c=(c-104)*(.78-.07*j)+87-10*j
        return np.dstack((c*a[...,None],a)),x0,y0
    def place(self,k,i,j,s,anchor,target):
        # One rigid camera registration. Retain all motion relative to the set.
        p,x0,y0=self.extract(k,i,j)
        x,y=np.array(target)+s*(np.array([x0,y0])-anchor)
        return cv.resize(p,None,fx=s,fy=s,interpolation=cv.INTER_AREA),round(x),round(y)
    def draw(self,out,t):
        for j in range(2):
            sample=self.sample(j,round(t*25))
            if sample is None:continue
            (p,x,y),shadow=sample
            if shadow:
                cx,cy,amount,rail=shadow
                yy,xx=np.ogrid[-20:21,-64:65]
                a=.41*np.exp(-.5*((xx/14)**2+((yy-2)/2.5)**2)) if rail else .24*np.exp(-.5*((xx/27)**2+(yy/6)**2))+.36*np.exp(-.5*((xx/10)**2+(yy/2.3)**2))
                roi=out[cy-20:cy+21,cx-64:cx+65]
                roi[:]=roi*(1-amount*a[...,None])
            x1,y1=max(0,x),max(0,y)
            x2,y2=min(out.shape[1],x+p.shape[1]),min(out.shape[0],y+p.shape[0])
            if x1>=x2 or y1>=y2:continue
            p=p[y1-y:y2-y,x1-x:x2-x]
            roi=out[y1:y2,x1:x2]
            roi[:]=np.clip(roi*(1-p[:,:,3:])+p[:,:,:3]+.5,0,255)
    def sample(self,j,n):
        X,Y=(668,545) if not j else (493,555)
        start=165 if not j else 212
        if n<start:
            # Extend horizontal entry outside the close-up. Translation ends before contact.
            impact,idx,s,ax,ay=(96,12,.645,700,448) if not j else (137,15,.65,501,446)
            dt=n-impact
            if dt < -idx:return None
            i=idx+dt if dt<=0 else round(idx+dt*(80-idx)/(start-1-impact))
            off=max(0,-dt-1)
            # Constant inbound speed until the last five frames of braking.
            tx=X-(49 if not j else 40)*(off**2/10 if off<5 else off-2.5)
            ty=Y-(.50 if not j else .59)*off**2
            if not j:
                ty+=.055*(ax-np.interp(i,[0,12,32,60,80],[220,405,445,620,700]))*s
            p=self.place('t5' if j else 't4',i,j,s,(ax,ay),(tx,ty))
            shadow=(round(tx+s*(np.interp(i,[12,32,60,80],[405,445,620,700])-ax)) if not j else X,round(ty),ease((dt+2)/2),True) if dt>=-1 else None
            return p,shadow
        i=n-start
        s=.76 if j else .645
        contact=57 if j else 54
        gx,gy=(660,949) if j else (799,879)
        if i<=80:
            p=self.place('t1' if j else 't3',i,j,s,(194,188),(X,Y))
            if i<= (21 if j else 34):
                return p,(X,Y,1-ease((i-(18 if j else 31))/3),True)
            return p,(gx,gy,ease((i-contact+3)/3),False)
        # Continue the feeding action only after the generated bird has already pecked.
        t=i-81
        if j:
            k='peck2'
            a=round(t*80/(374-start-81))
            anchor=(159,214)
            scale=.535
        else:
            k='peck1'
            a=round(t*80/(374-start-81))
            def track(vals):return np.interp(a,[0,10,16,21,27,36,47,65,80],vals)
            anchor=(track([166,187,187,208,226,257,278,280,289]),track([216,216,216,203,191,185,184,184,184]))
            scale=85/track([205,176,175,153,134,113,116,112,116])
            gx+=round(39*ease((a-16)/20))
            gy-=round(7*ease((a-16)/20))
        return self.place(k,a,j,scale,anchor,(gx,gy)),(gx,gy,1,False)

contacts=[(96,478,555),(137,493,555),(219,799,879),(269,660,949)]
