"""Export matched stills and 1:1 detail sheets after the common V3 finish."""
from pathlib import Path
import cv2 as cv
import numpy as np

dest=Path('r4/stills')
dest.mkdir(exist_ok=True)
names=['V3','V4A','V4B','V4C']
labels=['V3   /   London baseline','V4A   /   River light','V4B   /   Brick reflection','V4C   /   Combined + optics']
files=['r3/E5-L.mp4']+['r4/E5-'+k+'.mp4' for k in 'ABC']
caps=[cv.VideoCapture(f) for f in files]
def label(f,j):
    h,w=f.shape[:2]
    top=np.full((42,w,3),(38,32,27),np.uint8)
    cv.putText(top,labels[j],(15,28),cv.FONT_HERSHEY_SIMPLEX,.63,(240,242,244),1,cv.LINE_AA)
    return np.vstack([top,f])
def grid(imgs):
    t=[label(f,j) for j,f in enumerate(imgs)]
    return np.vstack([np.hstack(t[:2]),np.hstack(t[2:])])
for i in range(125):
    frames=[c.read()[1] for c in caps]
    assert all(f.shape==(1080,1920,3) for f in frames)
    if i not in [25,62,104]:continue
    n=562+i
    for name,f in zip(names,frames):
        cv.imwrite(str(dest/f'{name}-{n}.png'),f)
    cv.imwrite(str(dest/f'scene-{n}.jpg'),grid([cv.resize(f,(800,450),interpolation=cv.INTER_AREA) for f in frames]),[cv.IMWRITE_JPEG_QUALITY,97])
    cv.imwrite(str(dest/f'face-{n}.png'),grid([f[208:650,1040:1560] for f in frames]))
    cv.imwrite(str(dest/f'body-{n}.png'),grid([f[456:1056,915:1695] for f in frames]))
    cv.imwrite(str(dest/f'row-{n}.jpg'),np.hstack([label(cv.resize(f[200:,880:1760],(430,430),interpolation=cv.INTER_AREA),j) for j,f in enumerate(frames)]),[cv.IMWRITE_JPEG_QUALITY,98])
    for j,f in enumerate(frames[1:],1):
        diff=f.astype('f')-frames[0]
        print(n,names[j],*[np.round(diff[y:y+h,x:x+w].mean((0,1))[::-1],1) for x,y,w,h in [(1220,410,50,40),(1330,410,42,40),(1480,630,68,120)]])
