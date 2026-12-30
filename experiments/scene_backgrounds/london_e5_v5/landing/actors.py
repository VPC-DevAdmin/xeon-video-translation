"""Register Wan performances with the two rail contacts and the ground plane."""
from analyze import read,key,cv,np
from functools import lru_cache
def ease(q):
    u=max(0,min(1,q))
    return u*u*(3-2*u)
def interp(v,pts):
    x,y=zip(*pts)
    return float(np.interp(v,x,y))
def align(a,b,q):
    # Register silhouettes and internal features before resampling. Keep premultiplied alpha.
    if q<=.001:return a
    if q>=.999:return b
    def grey(p):
        return np.clip(225*(1-p[:,:,3])+p[:,:,1],0,255).astype('uint8')
    A,B=grey(a),grey(b)
    def warp(f,g,p,t):
        flow=cv.calcOpticalFlowFarneback(f,g,None,.5,4,19,5,7,1.5,0)
        yy,xx=np.mgrid[:f.shape[0],:f.shape[1]].astype('f')
        return cv.remap(p,xx-t*flow[:,:,0],yy-t*flow[:,:,1],cv.INTER_LINEAR)
    # Prefer a single registered pose at fast bill edges.
    r=warp(A,B,a,q)
    z=warp(B,A,b,1-q)
    return r if q<.5 else z

class Cast:
    def __init__(self):
        self.takes={k:read(k) for k in ['land1','land2','rest','hop1','peck1','peck2']}
        self.stats={k:np.loadtxt('v5/'+k+'.csv') for k in self.takes}
    @lru_cache(maxsize=512)
    def sprite(self,k,i,j):
        f=self.takes[k][i]
        m=key(f)
        _,x,y,w,h,area=self.stats[k][i]
        x0,y0=max(0,int(x)-5),max(0,int(y)-5)
        sl=np.s_[y0:int(y+h)+5,x0:int(x+w)+5]
        a=m[sl]
        b,g,r=cv.split(f[sl].astype('f'))
        g=np.minimum(g,(b+r)*.5+9)
        # Slightly darker bird nearer the lens. Neutralise green spill, keep neck iridescence.
        im=cv.merge((b,g,r))
        im=.74*im+.26*im.mean(2,keepdims=True)
        im=(im-104)*(.78-.07*j)+87-10*j
        a=cv.GaussianBlur(a,(3,3),.52)
        return np.dstack((im*a[:,:,None],a)),x0,y0
    def pose(self,k,index,j,size,ax=None,ay=None,unit=None,angle=0):
        # Resample a short take around its tracked toes. The local coordinate origin is (112,150).
        def single(i):
            im,x0,y0=self.sprite(k,i,j)
            _,x,y,w,h,_=self.stats[k][i]
            xref=x+w*.5 if ax is None else ax
            yref=y+h if ay is None else ay
            scale=size/(unit or w)
            M=cv.getRotationMatrix2D((0,0),angle,scale)
            # Register the folded torso about the toes, independently of the wing envelope.
            if k=='land1':
                u=ease((i-21)/11)
                M[:,0]*=1+.035*u
                M[:,1]*=1+u*.16
            elif k=='land2':M[:,1]*=1.08
            elif k=='peck2':M[:,1]*=1.10
            elif k=='peck1':M[:,1]*=1.045
            elif k=='hop1':M[:,1]*=1+.09*ease(i/12)
            M[:,2]=[112,150]-M[:,:2]@[xref-x0,yref-y0]
            return cv.warpAffine(im,M,(224,216),flags=cv.INTER_LINEAR)
        i=int(index)
        if i==80 or i==index:return single(i)
        if k.startswith("land") or (k=="hop1" and index>=24):
            return single(round(index))
        return align(single(i),single(i+1),index-i)
    def perched(self,j,size,t,arrival,jump):
        # The feet remain over the same point through the head turns.
        if j:idx=interp(t,[(arrival,0),(5.8,5),(6.3,16),(7.3,23),(7.95,41),(8.3,50),(8.8,48),(jump-.9,0)])
        else:idx=interp(t,[(arrival,0),(4.5,3),(5.1,13),(5.45,14),(6.1,20),(6.4,18),(7,2),(jump-.86,0)])
        r=self.pose('rest',idx,j,size,194,178,143)
        if t>jump-.86:
            n=interp(t,[(jump-.86,0),(jump-.64,6),(jump-.24,14),(jump,25)])
            r=self.pose('hop1',n,j,size,193,178,144+13*ease(n/5))
        return r
    def glide(self,j,u,size):
        if u<.63:
            # Full wingbeats at video rate, sampled from the unoccluded first take.
            phase=(u*(4.3 if j else 5.6)+.12*j)%1
            idx=interp(phase,[(0,0),(.43,5),(1,10)])
            _,x,y,w,h,_=self.stats['land2'][round(idx)]
            X=interp(idx,[(0,159),(5,181),(10,196)])
            Y=interp(idx,[(0,177),(5,179),(10,182)])
            return self.pose('land2',idx,j,size,X,Y,100)
        q=(u-.63)/.37
        idx=interp(q,[(0,15),(.24,23),(.43,27),(.78,34),(1,40)])
        ax=interp(idx,[(15,210),(22,231),(30,264),(40,300)])
        ay=interp(idx,[(15,211),(22,244),(30,260),(40,286)])
        return self.pose('land1',idx,j,size,ax,ay,interp(idx,[(15,111),(26,109),(40,94)]))
    def ground(self,j,size,elapsed):
        if j:
            n=interp(elapsed,[(0,9),(.5,17),(.85,24),(1.5,34),(1.87,41),(2.32,49),(2.63,55),(3.14,63),(3.8,76),(4.4,80)])
            pitch=8*max(0,1-abs(n-41)/4)+7*max(0,1-abs(n-55)/4)
            return self.pose('peck2',n,j,size,159,213,187,-pitch)
        n=interp(elapsed,[(0,10),(.52,16),(1.63,36),(2.11,44),(2.6,53),(3.48,62),(4.12,70),(4.6,76),(5.1,80),(5.98,68)])
        s=interp(n,[(10,176),(16,175),(21,153),(27,134),(36,113),(47,116),(65,112),(75,116)])
        # The walk moves into depth in the generated take. Compensate perspective drift.
        by=interp(n,[(10,216),(16,216),(21,203),(30,195),(42,186),(80,184)])
        pitch=9*max(0,1-abs(n-44)/3)+10*max(0,1-abs(n-52)/3)+8*max(0,1-abs(n-73)/4)
        return self.pose('peck1',n,j,size,187+max(0,n-16)*.1 if n<17 else interp(n,[(16,187),(20,204),(24,216),(31,236),(37,258),(44,277),(65,280),(75,289)]),by,s,-pitch)
    @lru_cache(maxsize=128)
    def touchdown(self,j,ground,frame):
        # frame zero is first contact, positive frames are weight transfer.
        size=[74,91][j]
        u=size/91
        goal=self.ground(j,size,max(0,frame)/25) if ground else self.pose('rest',max(0,frame)*(.294 if j else .24),j,size,194,178,143)
        if frame>=10:return goal
        # Keep the brake stroke until the toes reach the surface.
        idx=interp(frame,[(-9,15),(-6,18),(-3,20),(-1,22),(0,23),(1,24),(2,25),(3,26),(4,27),(5,28),(6,30),(7,32),(8,34),(9,36)])
        ax=interp(idx,[(15,210),(22,231),(25,242),(27,253),(30,264),(34,277),(36,287)])
        ay=interp(idx,[(15,211),(22,244),(25,248),(28,257),(30,260),(34,267),(36,274)])
        fly=self.pose('land1',idx,j,size,ax,ay,interp(idx,[(15,111),(26,109),(40,94)]))
        if frame<0:return fly
        yy,xx=np.mgrid[:216,:224].astype('f')
        # Align the flight and rest poses at the toes, breast, tail and head.
        # In flight the torso is lower and the tail is carried higher.
        x=(xx-112)/u
        y=(yy-150)/u
        a=ease(frame/9)
        b=ease((frame-3)/6)
        head=np.clip((x+12)/25,0,1)*np.clip((-y-21)/22,0,1)
        foot=np.clip((-y-2)/17,0,1)
        dx=(-5+head*6)*foot
        dy=(6-head*(11 if not ground else (30 if not j else 18)))*foot
        # Brief compression and recovery while the feet stay fixed.
        drop=interp(frame,[(0,0),(2,7),(3,7),(7,-1),(10,0)])*foot
        def move(im,amount):
            return cv.remap(im,xx-u*amount*dx,yy-u*(amount*dy+drop),cv.INTER_LINEAR)
        f=move(fly,a)
        r=move(goal,a-1)
        # Register internal detail before exchanging the folded wing texture.
        if 0<b<1:
            def warp(src,dst,t):
                def gray(z):return np.clip(z[:,:,1]+206*(1-z[:,:,3]),0,255).astype('uint8')
                v=cv.calcOpticalFlowFarneback(gray(src),gray(dst),None,.5,4,21,5,7,1.5,0)
                return cv.remap(src,xx-t*v[:,:,0]*foot,yy-t*v[:,:,1]*foot,cv.INTER_LINEAR)
            f,r=warp(f,r,b),warp(r,f,1-b)
        mix=np.maximum(b,np.clip((y+15)/9,0,1)*np.clip((x+25)/9,0,1))[...,None]
        return f*(1-mix)+r*mix

    def actor(self,j,t):
        X,Y,size,arrival,jump,gx,gy,duration=[(638,547,74,4.0,7.96,805,882,.79),(441,558,91,5.12,9.84,725,954,.91)][j]
        start=arrival-[1.29,1.06][j]
        if t<start:return
        rail=ground=0
        if t<arrival:
            u=(t-start)/(arrival-start)
            dt=round((t-arrival)*25)
            x=X-(X+85)*(1-u)**1.82
            y=Y-(185+74*j)*(1-u)**1.48-7*np.sin(np.pi*u)
            p=self.touchdown(j,False,dt) if dt>=-9 else self.glide(j,u*.62/(1-10/(25*(arrival-start))),size*(1+.12*(1-u)))
            rail=ease((u-.91)/.09)
        elif t<=jump:
            x,y=X,Y
            rail=1
            dt=round((t-arrival)*25)
            p=self.touchdown(j,False,dt) if dt<10 else self.perched(j,size,t,arrival,jump)
        else:
            duration=round(duration*25)/25
            u=(t-jump)/duration
            if u<1:
                # A small push upwards, then gravity followed by a braking flare.
                x=X+(gx-X)*(u+.235*np.sin(np.pi*u))
                y=Y+(gy-Y)*interp(u,[(0,0),(.1,-.035),(.2,-.015),(.35,.086),(.6,.441),(.78,.775),(.91,.955),(1,1)])
                if u<.145:
                    p=self.pose('hop1',25+u*14,j,size,191,179,147)
                elif u<.6:
                    p=self.glide(j,(u-.145)*1.35,size*.98)
                    # Pitch forward during the dive, recover before the flare.
                    rot=cv.getRotationMatrix2D((112,126),-26*np.sin((u-.145)*np.pi/.455),1.)
                    p=cv.warpAffine(p,rot,(224,216))
                else:
                    p=self.touchdown(j,True,round((u-1)*duration*25))
                rail=1-ease(u/.12)
                ground=ease((u-.78)/.22)
            else:
                e=t-jump-duration
                x=gx if j else gx+42*ease((e-.5)/1.26)
                y=gy if j else gy-7*ease((e-.5)/1.26)
                ground=1
                p=self.touchdown(j,True,round(e*25)) if e<.4 else self.ground(j,size,e)
        return p,x,y,rail,ground
    def draw(self,out,t):
        for j in range(2):
            item=self.actor(j,t)
            if item is None:continue
            p,x,y,rail,ground=item
            # Soft contact occlusion and an overcast shadow below each bird.
            if rail+ground>0:
                yy,xx=np.ogrid[-20:21,-68:69]
                shade=rail*.42*np.exp(-.5*((xx/14)**2+((yy-3)/2.5)**2))
                shade+=ground*(.24*np.exp(-.5*(((xx+6)/27)**2+(yy/6)**2))+.37*np.exp(-.5*((xx/10)**2+(yy/2.3)**2)))
                shadow=out[round(y)-20:round(y)+21,round(x)-68:round(x)+69]
                shadow[:]=shadow*(1-shade[...,None])
            x0,y0=int(x)-112,int(y)-150
            # Short directional shutter over the trajectory, without ghost feathers.
            if not (rail==1 or ground==1) and t>0:
                future=self.actor(j,t+.006)
                dx,dy=future[1]-x,future[2]-y
                total=p.copy()
                for step in (-1,-.5,.5,1):
                    total+=cv.warpAffine(p,np.float32([[1,0,dx*step],[0,1,dy*step]]),(224,216))
                p=total*.2
            # Decay defocus continuously through landing instead of cutting to sharp.
            dt=min(abs(t-(5.12 if j else 4)),abs(t-(10.76 if j else 8.76)))
            p=cv.GaussianBlur(p,(0,0),.53+.68*(1-ease(dt/.39)))
            if x0<0:p=p[:,-x0:];x0=0
            roi=out[y0:y0+len(p),x0:x0+p.shape[1]]
            roi[:]=np.clip(roi*(1-p[:,:,3:])+p[:,:,:3]+.5,0,255)
