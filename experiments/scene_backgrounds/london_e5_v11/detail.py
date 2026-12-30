"""Separate fine contrast from grain and resampling. Compare same-size inputs only."""
from pathlib import Path
import cv2 as cv
import numpy as np
from measure import frame,REGIONS

d=Path('v11')
source=frame('v8/new85.mp4')
subject=cv.copyMakeBorder(source[:,:-36],0,0,36,0,cv.BORDER_REPLICATE)
plate=frame('v8/V8B.mp4')
decoded=frame('v11/motion/London-E5-V11E.mp4')
png=cv.imread('v11/check/V11E-120.png')
pre=cv.imread('v11/check/pregrain-V11E-120.png')
weather=np.loadtxt('v9/weather.csv',delimiter=',')
pre=np.clip(np.rint(pre*weather[120,1]**(1/2.2)),0,255).astype('uint8')
boxes={**REGIONS,'watch':(1518,846,1582,949),'strap':(1243,608,1314,749)}
def bands(f):
    y=f.astype('f')@np.array([.0722,.7152,.2126],'f')
    return [y-cv.GaussianBlur(y,(0,0),1),cv.GaussianBlur(y,(0,0),1)-cv.GaussianBlur(y,(0,0),4)]
layers=[bands(im) for im in [subject,plate,pre,png,decoded]]
print('Source, pre-grain, encoder input, decoded. Values are 1080p luma standard deviations.')
for n,(x,y,r,b) in boxes.items():
    src=layers[int(n in ('bridge','window','brick','paving'))]
    for j in [0,1]:
        a=[l[j][y:b,x:r] for l in [src,*layers[2:]]]
        print(n,['fine','mid'][j],np.round([v.std() for v in a],2),'source correlation',np.round([np.corrcoef(a[0].flatten(),v.flatten())[0,1] for v in a[1:]],2))

from compare import label,save
target=cv.resize(cv.imread('reference/London-E5-target.png'),(1920,1080),interpolation=cv.INTER_CUBIC)
rows=[]
for n,(x,y,r,b) in [('Knit',(1064,633,1248,759)),('Mic',(1236,524,1420,650)),
                     ('Strap',(1220,578,1404,704)),('Watch',(1450,824,1634,950)),
                     ('Brick',(795,323,979,449))]:
    blocks=[]
    for k,f in zip(['Input','V11E','Photo'],[plate if n=='Brick' else subject,decoded,target]):
        tile=cv.resize(f[y:b,x:r],(368,252),interpolation=cv.INTER_NEAREST)
        blocks.append(label(tile,k))
    rows.append(np.hstack(blocks))
save('native-detail',np.vstack(rows))
