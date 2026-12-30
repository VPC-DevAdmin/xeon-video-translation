"""Compare aligned presenter crops and measure changes on the decoded exports."""
from pathlib import Path
import cv2 as cv
import numpy as np
import subprocess as sp

d = Path('v10/motion')
labels = ['V9E','V10A','V10B','V10C']
paths = [Path('v9/motion/London-E5-V9E.mp4'), *(d/f'London-E5-{k}.mp4' for k in labels[1:])]
caps = [cv.VideoCapture(str(p)) for p in paths]
regions = dict(hair=(1130,204,1460,325), face=(1205,325,1385,480),
               hands=(1040,762,1550,1050), sleeve=(860,580,1060,960),
               knit=(997,660,1120,770), brick=(815,160,945,640), bridge=(240,140,710,530))
def gray(frame):
    return cv.cvtColor(frame,cv.COLOR_BGR2GRAY)

def title(frame,label):
    cv.rectangle(frame,(0,0),(150,51),(23,23,23),-1)
    cv.putText(frame,label,(18,37),cv.FONT_HERSHEY_DUPLEX,1,(255,255,255),2,cv.LINE_AA)
    return frame

def sample(frame,dx):
    values=[]
    for name,(x,y,r,b) in regions.items():
        shift=0 if name in ('brick','bridge') else dx
        patch=gray(frame[y:b,x+shift:r+shift])
        values.append(cv.GaussianBlur(patch,(5,5),1.1))
    return values

writer=sp.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24',
    '-s','1920x1080','-r','25','-i','-','-i',str(paths[0]),'-map','0:v','-map','1:a',
    '-vf','scale=out_color_matrix=bt709','-colorspace','bt709','-color_trc','bt709',
    '-color_primaries','bt709','-c:v','libx264','-crf','17','-preset','veryfast',
    '-pix_fmt','yuv420p','-c:a','copy','-movflags','+faststart',str(d/'Comparison.mp4')],stdin=sp.PIPE)
steps=[]
prev=None

for i in range(750):
    fs=[cap.read()[1] for cap in caps]
    assert all(f is not None and f.shape==(1080,1920,3) for f in fs),i
    patches=[sample(f,x) for f,x in zip(fs,[36]*4)]
    if prev is not None:
        steps.append([[cv.mean(cv.absdiff(a,b))[0] for a,b in zip(cur,old)] for cur,old in zip(patches,prev)])
    prev=patches
    tiles=[title(cv.resize(f,(960,540),interpolation=cv.INTER_AREA),k) for f,k in zip(fs,labels)]
    row=np.vstack([np.hstack(tiles[:2]),np.hstack(tiles[2:])])
    writer.stdin.write(row.tobytes())
    if i in (120,250,311,468,560,668,700):
        cv.imwrite(str(d/f'grid-{i}.jpg'),row,[cv.IMWRITE_JPEG_QUALITY,95])
        crops=[title(f[490:1030,870:1830].copy(),k) for f,k in zip(fs,labels)]
        cv.imwrite(str(d/f'detail-{i}.jpg'),np.vstack([np.hstack(crops[:2]),np.hstack(crops[2:])]),[cv.IMWRITE_JPEG_QUALITY,97])
writer.stdin.close()
assert writer.wait()==0 and not any(c.grab() for c in caps)

a=np.array(steps)
np.savetxt(d/'changes.csv',a.reshape(749,-1),delimiter=',',header=','.join(k+'_'+n for k in labels for n in regions))
for j,n in enumerate(regions):
    change=a[:,:,j]
    print(n,'p95',np.round(np.percentile(change,95,axis=0),3),'peak frames',change.argmax(0)+1,
          'max',np.round(change.max(0),3),'max excess',np.round((change[:,1:]-change[:,:1]).max(0),3))
log = [line.split() for line in (d/'render.log').read_text().splitlines() if line.startswith('change ')]
for k in labels[1:]:
    rows=np.array([[int(n) for n in [r[1],*r[3:]]] for r in log if r[2]==k])
    assert np.array_equal(rows[:,0],np.arange(750))
    print(k,'pixel delta max, nonzero count, >2 count, median/p95/max',np.percentile(rows[:,1:],[50,95,100],axis=0),'peak >2 at',rows[:,3].argmax())
