"""Inspect normalized matched crops and quantify changes after encoding."""
from pathlib import Path
import numpy as np
import cv2 as cv

d=Path('v10/motion')
keys=['V9E','V10A','V10B','V10C']
paths=[Path('v9/motion/London-E5-V9E.mp4')]+[d/f'London-E5-{k}.mp4' for k in keys[1:]]
caps=[cv.VideoCapture(str(p)) for p in paths]
log=(d/'render.log').read_text().splitlines()
counts=np.array([int(line.split()[-1]) for line in log if line.startswith('change ') and 'V10C' in line])
peak=int(counts.argmax())
print('strongest sleeve effect',peak,peak/25,'seconds')
regions={'parapet':(90,669,305,704),'paving':(660,885,910,1060),'brick':(876,560,960,700),
         'knit left':(1065,635,1170,749),'knit right':(1480,630,1570,755),'face':(1260,330,1392,464)}
changes=[]
def crop(f,rect):
    x,y,r,b=rect
    return f[y:b,x:r]
def label(f,t):
    f=f.copy()
    cv.rectangle(f,(0,0),(148,35),(21,21,21),-1)
    cv.putText(f,t,(9,25),cv.FONT_HERSHEY_DUPLEX,.7,(250,250,250),1,cv.LINE_AA)
    return f
def save(name,img):
    cv.imwrite(str(d/(name+'.jpg')),img,[cv.IMWRITE_JPEG_QUALITY,96])
strips={}
for i in range(750):
    fs=[cap.read()[1] for cap in caps]
    gray=[cv.cvtColor(f,cv.COLOR_BGR2GRAY) for f in fs]
    changes.append([[cv.mean(crop(g,r))[0] for r in regions.values()] for g in gray])
    if i==560:
        for k,(name,rect) in enumerate([('terrace',(330,435,1080,1025)),('fabric',(958,504,1708,849))],1):
            save(name,np.hstack([label(crop(fs[j],rect),keys[j]) for j in (0,k)]))
    for frame,name,rect in [(peak,'motion',(930,604,1140,970)),(468,'hands',(1060,760,1570,1050)),(668,'head',(1175,210,1480,539))]:
        if abs(i-frame)<=2:
            if name=='motion':
                # Sample both sides because either elbow can drive the peak.
                tiles=[np.hstack([crop(f,rect),crop(f,(1515,604,1725,970))]) for f in fs]
            else:
                tiles=[crop(f,rect) for f in fs]
            strips.setdefault(name,[]).append(np.vstack([label(tile,key) for tile,key in zip(tiles,keys)]))
for name,cols in strips.items():
    save(name,np.hstack(cols))
values=np.array(changes)
diff=values[:,1:]-values[:,:1]
for j,n in enumerate(regions):
    print(n,'median signed difference',np.median(diff[:,:,j],axis=0).round(3),'p99 absolute temporal step of difference',np.percentile(np.abs(np.diff(diff[:,:,j],axis=0)),99,axis=0).round(3))
