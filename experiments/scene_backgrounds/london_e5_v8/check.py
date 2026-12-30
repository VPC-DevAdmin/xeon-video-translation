import cv2 as cv, numpy as np
def read(name):
    c=cv.VideoCapture('v8/'+name+'.mp4')
    rows=[]; canopy=[];paving=[]
    for n in range(750):
        ok,f=c.read()
        assert ok
        canopy.append(cv.cvtColor(f[0:165,195:400],cv.COLOR_BGR2GRAY))
        paving.append(cv.cvtColor(f[790:,630:950],cv.COLOR_BGR2GRAY))
        if n in [0,240,390,500,517,543,575,713]:
            rows.append(np.hstack([f[:165,195:400], f[875:1040,610:968],f[875:1040,1640:1910]]))
    print(name)
    for data in [canopy,paving]:
        steps=np.abs(np.diff(np.stack(data).astype('i2'),axis=0)).mean((1,2))
        print('per 3s',np.round([np.mean(steps[i:i+75]) for i in range(0,749,75)],2))
    cv.imwrite('v8/'+name+'.jpg',np.vstack(rows))
for k in ['V7b','V8A','V8B']:read(k)
