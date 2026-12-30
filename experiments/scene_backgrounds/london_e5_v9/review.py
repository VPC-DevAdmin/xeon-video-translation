"""Validate isolation, export lossless originals, crops and an offline A/B viewer."""
from pathlib import Path
import cv2 as cv
import numpy as np
import base64,json,zipfile
d=Path('v9')
labels=['V8C','V9A','V9B','V9C','V9D','V9E']
frames=[120,200,320,560]
cap=cv.VideoCapture('v8/London-E5-V8C-H.mp4')
data={}
def grid(imgs,cols):
    return np.vstack([np.hstack(imgs[n:n+cols]) for n in range(0,len(imgs),cols)])
def label(f,title):
    a=f.copy()
    cv.rectangle(a,(6,5),(84,34),(27,29,31),-1)
    cv.putText(a,title,(15,26),0,.6,(240,245,245),1,cv.LINE_AA)
    return a
def save(name,im):
    assert cv.imwrite(str(d/(name+'.jpg')),im,[cv.IMWRITE_JPEG_QUALITY,97])
with zipfile.ZipFile(d/'London-E5-stills.zip','w') as z:
    for n in frames:
        fs=[]
        for v in labels:
            key=f'{v}-{n}'
            file=d/'stills'/(key+'.png')
            f=cv.imread(str(file))
            assert f.shape==(1080,1920,3)
            fs.append(f)
            z.write(file,file.name)
            data[key]='data:image/png;base64,'+base64.b64encode(file.read_bytes()).decode()
        cap.set(1,n)
        ok,ref=cap.read()
        assert ok
        diff=[cv.absdiff(fs[0],f) for f in fs]
        print(n,'V8C video MAE',round(cv.absdiff(ref,fs[0]).mean(),2),'changed pixels >2',[(f.max(2)>2).sum().item() for f in diff])
        assert cv.absdiff(ref,fs[0]).mean()<6
        assert not diff[1][320:450,1240:1360].any()
        assert not diff[2][:,:850].any() and not diff[3][:,:850].any()
        assert all(d.max()>3 for d in diff[1:])
        save(f'grid-{n}',grid([label(cv.resize(f,(640,360),interpolation=cv.INTER_AREA),k) for f,k in zip(fs,labels)],2))
        save(f'faces-{n}',grid([label(f[198:582,1080:1512],k) for f,k in zip(fs,labels)],3))
        save(f'body-{n}',grid([label(cv.resize(f[190:,870:1770],(450,445),interpolation=cv.INTER_AREA),k) for f,k in zip(fs,labels)],3))
        save(f'focus-{n}',grid([label(f[350:680,280:1060],k) for f,k in zip(fs[:2],labels)],1))
        save(f'edges-{n}',grid([label(np.hstack([f[240:500,1120:1300],f[700:960,876:1100],f[700:960,1500:1710]]),k) for f,k in zip([fs[0],fs[3]],['V8C','V9C'])],1))
        save(f'pair-{n}',grid([label(cv.resize(f,(960,540),interpolation=cv.INTER_AREA),k) for f,k in zip([fs[0],fs[-1]],['V8C','V9E'])],1))
assert len(data)==24
(d/'London-E5-V9.html').write_text((d/'viewer.html').read_text().replace('__STILLS__',json.dumps(data)))
