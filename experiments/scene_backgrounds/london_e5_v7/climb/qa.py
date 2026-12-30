"""Inspect the final encoded speaker shot and make a full-width slow review without blends."""
import cv2 as cv, numpy as np, subprocess as sp
movie='v7b/London-E5-V7b-H.mp4'
cap=cv.VideoCapture(movie)
assert cap.get(5)==25 and int(cap.get(7))==375
pics=[]
for i in range(375):
    ok,f=cap.read()
    assert ok and f.shape==(1080,1920,3)
    if i in [0,100,166,210,226,230,234,238,242,246,250,255,260,270,300,374]:
        pic=cv.resize(f,(480,270),interpolation=cv.INTER_AREA)
        cv.putText(pic,'%.2f s'%(i/25),(5,24),0,.62,(250,250,250),1,cv.LINE_AA)
        pics.append(pic)
    if i in (30,175,230,242,252,270,325):
        cv.imwrite(f'v7b/frame-{i}.jpg',f,[cv.IMWRITE_JPEG_QUALITY,96])
assert not cap.read()[0]
cap.release()
cv.imwrite('v7b/timeline.jpg',np.vstack([np.hstack(pics[k:k+4]) for k in range(0,16,4)]))
def digest(path):
    return sp.check_output(['ffmpeg','-v','error','-i',path,'-map','0:a','-c','copy','-f','hash','-'])
assert digest(movie)==digest('v5/job/new85.mp4')
sp.run(['ffmpeg','-v','error','-y','-ss','8','-t','4.4','-i',movie,'-an','-vf','setpts=2*PTS','-r','12.5','-crf','15','-movflags','+faststart','v7b/departure-half.mp4'],check=True)
print('Verified 375 frames at 25 fps, 1080p and matching audio.')
