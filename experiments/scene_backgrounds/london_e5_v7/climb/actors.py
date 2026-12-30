"""V7b preserves V7 takes, timing and all movement before toe-off."""
from importlib.util import spec_from_file_location,module_from_spec
import cv2 as cv
import numpy as np
spec=spec_from_file_location('ground','v7/actors.py')
ground=module_from_spec(spec)
spec.loader.exec_module(ground)

class Cast(ground.Cast):
    def sample(self,j,n):
        dt=n-self.marks[j][4]
        if dt<0:return super().sample(j,n)
        if dt>32:return None
        return self.flight(j,dt)

    @staticmethod
    def route(j,t):
        # Screen-space tangents. Climb just inside the parapet before banking.
        if j==3:
            return 1798-2*t-.47*t*t,810-36*t-.52*t*t
        x,y,vx,vy,ax,ay,bank=[
            (681,875,4,47,1.12,1.16,18),
            (930,946,10,46,1.14,.91,20),
            (834,800,6,37.5,1.02,.68,20)][j]
        d=min(t,bank)
        extra=max(t-bank,0)
        return (x-vx*t-ax*d*(d+2*extra),
                y-vy*t+ay*d*(d+2*extra))

    def flight(self,j,dt):
        X,Y,size,side,_,key,off=self.marks[j]
        x,y=self.route(j,dt)
        if x < -120 or y < -120:return None
        if dt<=2:
            take,i=key,off+dt
            ax,ay={0:[(266,300),(324,269),(412,216)],
                   1:[(266,306),(296,248),(345,196)],
                   3:[(227,378),(292,377),(353,312)]}[key][dt]
        else:
            take=(7,8,9,7)[j]
            i=dt-2
            # Compensate slow drift in the tracking shot without normalizing
            # the instantaneous wing envelope or changing the wingbeat.
            ax=(np.interp(i,[0,2,7,15,22],[316,355,375,406,425]),
                313+2*i,315+i, np.interp(i,[0,2,7,15,22],[316,355,375,406,425]))[j]
            ay=(314-2*i,304-1.3*i,308,314-2*i)[j]
        # Hold scale on the terrace. Recede only after the bird clears the rail.
        depth=1+.008*dt if j==3 else 1/(1+.015*max(0,dt-8))
        return take,i,ax,ay,x,y,size/186*depth,side,Y,size

    def sprite(self,key,i,j):
        p,x0,y0=super().sprite(key,i,j)
        launch,off=self.marks[j][5:]
        if key==launch and i>=off:
            dt=i-off
        elif key in (7,8,9):
            dt=i+2
        else:
            return p,x0,y0
        # Pitch the complete airborne pose into the climb. Preserve the source wing cycle.
        pitch=(29,17,25,34)[j]*ground.ease((dt+1)/3)
        if j==3:pitch+=26*ground.ease(dt/13)
        if j!=3:pitch*=1-ground.ease((dt-4)/10)
        if pitch==0:return p,x0,y0
        h,w=p.shape[:2]
        pad=72
        M=cv.getRotationMatrix2D((w*.5,h*.5),pitch,1)
        M[:,2]+=pad
        return cv.warpAffine(p,M,(w+2*pad,h+2*pad)),x0-pad,y0-pad
