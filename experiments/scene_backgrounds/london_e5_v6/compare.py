"""Check all four contacts in the final composite and compare to V5c at native cadence."""
import cv2 as cv,numpy as np,subprocess as sp
from actors import contacts
vs=[cv.VideoCapture(k) for k in ('v5c/London-E5-V5c.mp4','v6/London-E5-V6.mp4')]
enc=sp.Popen('ffmpeg -v error -y -f rawvideo -pix_fmt bgr24 -s 1280x576 -r 25 -i - -c:v libx264 -crf 14 -pix_fmt yuv420p -movflags +faststart v6/compare.mp4'.split(),stdin=sp.PIPE)
rows=[]
for idx,((new,x,y),(old,x0,y0)) in enumerate(zip(contacts,[(100,638,547),(128,441,558),(219,805,882),(269,725,954)])):
    row=[]
    for v,t in zip(vs,[old,new]):v.set(cv.CAP_PROP_POS_FRAMES,t-35)
    for dt in range(-35,25):
        halves=[]
        for v,tx,ty,name in zip(vs,(x0,x),(y0,y),('V5c','V6')):
            ok,f=v.read()
            assert ok
            if name=='V6' and dt in (-10,-6,-4,-2,0,2,4,8):
                row.append(f[ty-137:ty+25,tx-100:tx+80])
            crop=cv.resize(f[ty-420:ty+60,tx-376:tx+158],(640,576))
            crop[:34]=25
            cv.putText(crop,f'{name}    {"Rail" if idx<2 else "Ground"} {1+idx%2}',(14,24),0,.7,(245,245,245),1,cv.LINE_AA)
            halves.append(crop)
        enc.stdin.write(np.hstack(halves).tobytes())
    rows.append(np.hstack(row))
enc.stdin.close()
assert enc.wait()==0
cv.imwrite('v6/inspection.jpg',np.vstack(rows))
