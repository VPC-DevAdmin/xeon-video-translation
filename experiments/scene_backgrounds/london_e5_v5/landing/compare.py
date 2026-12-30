"""Compare matched frames at 40% speed. No interpolation."""
import cv2 as cv
import numpy as np
import subprocess as sp
videos=[cv.VideoCapture(f'v5{v}/London-E5-V5{v}.mp4') for v in 'bc']
enc=sp.Popen('ffmpeg -v error -y -f rawvideo -pix_fmt bgr24 -s 1360x540 -r 10 -i - -c:v libx264 -pix_fmt yuv420p -crf 14 -movflags +faststart v5c/contacts.mp4'.split(),stdin=sp.PIPE)
rows=[]
for n,(frame,x,y) in enumerate([(100,638,547),(128,441,558),(219,805,882),(269,725,954)]):
    for v in videos:v.set(cv.CAP_PROP_POS_FRAMES,frame-13)
    row=[]
    for dt in range(-13,17):
        halves=[]
        for v,title in zip(videos,('V5b','V5c')):
            ok,f=v.read()
            assert ok
            if title=='V5c' and dt in (-4,-2,0,2,4,6,9,11):
                row.append(f[y-111:y+25,x-94:x+66])
            crop=cv.resize(f[y-215:y+55,x-190:x+150],(680,540))
            crop[:43]=25
            cv.putText(crop,f'{title}    {"Rail" if n<2 else "Ground"} {1+n%2}     {(frame+dt)/25:.2f}s     {dt:+d} frames',(16,30),0,.8,(245,245,245),1,cv.LINE_AA)
            halves.append(crop)
        enc.stdin.write(np.hstack(halves).tobytes())
    rows.append(np.hstack(row))
enc.stdin.close()
assert enc.wait()==0
cv.imwrite('v5c/inspection.png',np.vstack(rows))
