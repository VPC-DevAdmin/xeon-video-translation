"""Review a 4.8 s matched frame and compute the reference diagnostic."""
from pathlib import Path
import numpy as np
import cv2 as cv
import csv
from measure import REGIONS

d=Path('v11')
def metrics(im):
    y=cv.resize(im,(1672,941),interpolation=cv.INTER_AREA).astype('f') @ np.array([.0722,.7152,.2126],'f')
    band=cv.GaussianBlur(y,(0,0),1)-cv.GaussianBlur(y,(0,0),4)
    for name,rect in REGIONS.items():
        x,t,r,b=np.rint(np.array(rect)*np.tile([1672/1920,941/1080],2)).astype(int)
        yield name,round(float(y[t:b,x:r].mean()),2),round(float(band[t:b,x:r].std()),2)

def label(f,k):
    f=f.copy()
    cv.rectangle(f,(0,0),(min(140,len(k)*14+22),34),(20,22,22),-1)
    cv.putText(f,k,(9,24),cv.FONT_HERSHEY_DUPLEX,.64,(248,248,248),1,cv.LINE_AA)
    return f

def save(name,image):
    assert cv.imwrite(str(d/(name+'.jpg')),image,[cv.IMWRITE_JPEG_QUALITY,96])

def strip(frames):
    return np.vstack([np.hstack(frames[j:j+3]) for j in range(0,6,3)])

def review(fs):
    rows=[]
    for k,f in fs.items():
        vals=list(metrics(f))
        print(k, [v[2] for v in vals], 'means',[v[1] for v in vals])
        rows.extend([[k,*v] for v in vals])
    with (d/'contrast.csv').open('w') as fp:
        csv.writer(fp).writerows([['version','region','mean_y','band_std'],*rows])
    target=cv.resize(fs['Photo'],(1920,1080),interpolation=cv.INTER_CUBIC)
    for k in list(fs)[2:]:
        imgs=[fs['V9E'],fs[k],target]
        names=['V9E',k,'Photo']
        crops=[]
        for x,y,w,h in [(0,0,1920,1080),(936,265,864,486),(1080,570,704,396)]:
            crops.append(np.hstack([label(cv.resize(f[y:y+h,x:x+w],(608,342),interpolation=cv.INTER_AREA),n) for f,n in zip(imgs,names)]))
        save('compare-'+k,np.vstack(crops))
    order=['V9E','V11A','V11B','V11C','V11D','V11E' if 'V11E' in fs else 'Photo']
    save('grid-120',strip([label(cv.resize(fs[k],(640,360),interpolation=cv.INTER_AREA),k) for k in order]))

if __name__=='__main__':
    fs={'V9E':cv.imread('v9/stills/V9E-120.png'),'Photo':cv.imread('reference/London-E5-target.png')}
    for path in sorted((d/'check').glob('control-*.png')):
        n=path.stem.split('-')[-1]
        assert np.array_equal(cv.imread(str(path)),cv.imread('v9/stills/V9E-'+n+'.png')),path
        print('matching control',path.name)
    for path in sorted((d/'check').glob('V11?-120.png')):
        fs[path.name[:4]]=cv.imread(str(path))
    review(fs)
