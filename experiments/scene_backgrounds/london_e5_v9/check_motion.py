"""Compare aligned presenter crops and measure changes on the decoded exports."""
from pathlib import Path
import cv2 as cv
import numpy as np
import subprocess as sp

d = Path('v9/motion')
labels = ['V8C', 'V9A', 'V9E']
paths = [Path('v8/London-E5-V8C-H.mp4'), *(d/f'London-E5-{k}.mp4' for k in labels[1:])]
caps = [cv.VideoCapture(str(p)) for p in paths]
regions = dict(hair=(1130,204,1460,325), face=(1205,325,1385,480),
               hands=(1040,762,1550,1050), sleeve=(860,580,1060,960),
               brick=(815,160,945,640), bridge=(240,140,710,530))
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
    '-s','1920x720','-r','25','-i','-','-i',str(paths[0]),'-map','0:v','-map','1:a',
    '-vf','scale=out_color_matrix=bt709','-colorspace','bt709','-color_trc','bt709',
    '-color_primaries','bt709','-c:v','libx264','-crf','17','-preset','veryfast',
    '-pix_fmt','yuv420p','-c:a','copy','-movflags','+faststart',str(d/'Comparison.mp4')],stdin=sp.PIPE)
steps=[]
prev=None
sheets=[]
for i in range(750):
    fs=[cap.read()[1] for cap in caps]
    assert all(f is not None and f.shape==(1080,1920,3) for f in fs),i
    patches=[sample(f,x) for f,x in zip(fs,[0,0,36])]
    if prev is not None:
        steps.append([[cv.mean(cv.absdiff(a,b))[0] for a,b in zip(cur,old)] for cur,old in zip(patches,prev)])
    prev=patches
    row=np.hstack([title(cv.resize(f[180:,900+x:1700+x],(640,720),interpolation=cv.INTER_AREA),k)
                   for f,x,k in zip(fs,[0,0,36],labels)])
    writer.stdin.write(row.tobytes())
    if i in [120,200,320,560]:
        print('still MAE',i,[round(cv.mean(cv.absdiff(gray(f),cv.imread(f'v9/stills/{k}-{i}.png',0)))[0],2) for f,k in zip(fs,labels)])
    if i in (120,250,320,560,740):
        cv.imwrite(str(d/f'aligned-{i}.jpg'),row,[cv.IMWRITE_JPEG_QUALITY,95])
        sheets.append(np.hstack([title(cv.resize(f,(512,288),interpolation=cv.INTER_AREA),k) for f,k in zip(fs,labels)]))
writer.stdin.close()
assert writer.wait()==0 and not any(c.grab() for c in caps)
cv.imwrite(str(d/'scenes.jpg'),np.vstack(sheets))
a=np.array(steps)
np.savetxt(d/'changes.csv',a.reshape(749,-1),delimiter=',',header=','.join(k+'_'+n for k in labels for n in regions))
for j,n in enumerate(regions):
    change=a[:,:,j]
    print(n,'p95',np.round(np.percentile(change,95,axis=0),3),'peak frames',change.argmax(0)+1,
          'max',np.round(change.max(0),3),'largest E minus control at',np.argmax(change[:,2]-change[:,0])+1)
