"""Replace only the bird regions in the finished presenter shot."""
import numpy as np,cv2 as cv,subprocess as sp
cv.setNumThreads(4)
import sys;sys.path.append("v5")
from actors import Cast
cast=Cast()
original='v5/original.mp4'
reader=sp.Popen(['ffmpeg','-v','error','-i',original,'-pix_fmt','bgr24','-f','rawvideo','-'],stdout=sp.PIPE)
writer=sp.Popen(('ffmpeg -v error -y -f rawvideo -pix_fmt bgr24 -s 1920x1080 -r 25 -i - -i '+original+' -map 0:v -map 1:a -vf scale=out_color_matrix=bt709 -colorspace bt709 -color_primaries bt709 -color_trc bt709 -c:v libx264 -pix_fmt yuv420p -crf 14 -preset fast -movflags +faststart -c:a copy v5c/London-E5-V5c.mp4').split(),stdin=sp.PIPE)
new=cv.VideoCapture('v5c/bg.mp4')
gain=np.loadtxt('v5c/gain.txt')
rng=np.random.default_rng(25)
for i in range(375):
    f=np.frombuffer(reader.stdout.read(1080*1920*3),np.uint8).reshape(1080,1920,3).copy()
    ok,b=new.read();assert ok
    for j in range(2):
        a=cast.actor(j,i/25)
        if a is None:continue
        _,x,y,_,_=a
        x,y=round(x),round(y)
        sl=np.s_[max(0,y-190):y+100,max(0,x-170):min(x+171,932)]
        r=f[sl]
        if not r.size:continue
        yy,xx=np.ogrid[:r.shape[0],:r.shape[1]]
        d=np.minimum(np.minimum(yy,r.shape[0]-1-yy),np.minimum(xx if x>170 else 1000,r.shape[1]-1-xx))
        m=np.clip((d-5)/26,0,1)[...,None]
        z=(b[sl].astype('f')/255)**2.2
        w=np.clip((470-yy-max(0,y-190))/290+1,0,1)[...,None]
        w=w*w*(3-2*w)
        z=cv.GaussianBlur(z,(0,0),1.26)*(1-w)+cv.GaussianBlur(z,(0,0),1.85)*w
        z=.68*z+.32*cv.GaussianBlur(z,(0,0),.84)
        z=(z*gain[i])**(1/2.2)*255+rng.normal(0,1.95,m.shape)
        r[:]=np.clip(r*(1-m)+m*z+.5,0,255)
    writer.stdin.write(f.tobytes())
writer.stdin.close()
assert writer.wait()==reader.wait()==0
