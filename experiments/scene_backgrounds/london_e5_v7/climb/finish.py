"""Update the flight regions of the approved H render using its original matte and optics."""
import numpy as np, cv2 as cv, subprocess as sp
cv.setNumThreads(4)
src='v7/London-E5-V7-H.mp4'
caps=[cv.VideoCapture(f) for f in (src,'v7b/bg.mp4','../../kawaguchi-v4/inputs/parth-alpha-85.mkv')]
caps[2].set(1,437)
gain=np.loadtxt('v5/job/gain.txt')
rng=np.random.default_rng(17)
writer=sp.Popen(('ffmpeg -v error -y -f rawvideo -pix_fmt bgr24 -s 1920x1080 -r 25 -i - -i '+src+' -map 0:v -map 1:a -vf scale=out_color_matrix=bt709 -colorspace bt709 -color_primaries bt709 -color_trc bt709 -c:v libx264 -pix_fmt yuv420p -crf 12 -preset fast -movflags +faststart -c:a copy v7b/London-E5-V7b-H.mp4').split(),stdin=sp.PIPE)
tracks=[np.loadtxt(f'{root}/bird{j}.csv',delimiter=',') for root in ['v7','v7b'] for j in range(4)]
for n in range(375):
    for c in caps:assert c.grab()
    f=caps[0].retrieve()[1]
    if 230<=n<=268:
        b=caps[1].retrieve()[1]
        a=caps[2].retrieve()[1][:,:,0]
        # Cover the union of original and revised flight silhouettes.
        mask=np.zeros((1080,1920),np.uint8)
        for j,track in enumerate(tracks):
            if n>=len(track) or n<(236,241,230,244)[j%4]:continue
            x,y,r,d=track[n,3:7].astype(int)
            cv.rectangle(mask,(x-20,y-20),(r+20,d+20),255,-1)
        for x,y,w,h in cv.connectedComponentsWithStats(mask)[2][1:,:4]:
            l=max(0,x-20);t=max(0,y-20)
            roi=np.s_[t:y+h+20,l:x+w+20]
            m=cv.GaussianBlur(mask[roi],(0,0),4)/255
            m*=1-a[roi]/255
            m=m[:,:,None]
            z=(b[roi].astype('f')/255)**2.2
            q=np.clip((760-t-np.arange(len(z),dtype='f'))/290,0,1)[:,None,None]
            q=q*q*(3-2*q)
            z=cv.GaussianBlur(z,(0,0),1.26)*(1-q)+cv.GaussianBlur(z,(0,0),1.85)*q
            z=.68*z+.32*cv.GaussianBlur(z,(0,0),.84)
            z=(z*gain[n])**(1/2.2)*255+rng.normal(0,1.95,m.shape)
            f[roi]=np.clip(f[roi]*(1-m)+z*m+.5,0,255)
    writer.stdin.write(f.tobytes())
writer.stdin.close()
assert writer.wait()==0
