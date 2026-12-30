"""Record source bounds and show each generated performance prior to selection."""
import cv2 as cv
import numpy as np
from pathlib import Path
def bounds(f):
    b,g,r=cv.split(f.astype('f'))
    m=(g-np.maximum(b,r)<45).astype('uint8')
    stats=cv.connectedComponentsWithStats(m)[2][1:]
    return max(stats,key=lambda s:s[4],default=[0]*5)

def inspect(path):
    name=path.stem.split('-')[0]
    cap=cv.VideoCapture(str(path))
    frames=[]
    for i in range(81):
        ok,f=cap.read()
        assert ok,(path,i)
        frames.append((f,bounds(f)))
    cap.release()
    np.savetxt('v7/'+name+'.csv',[ [i,*s] for i,(_,s) in enumerate(frames)],fmt='%d')
    pics=[]
    for i,(f,(x,y,w,h,area)) in enumerate(frames):
        if area<80:continue
        c=cv.getRectSubPix(f,(320,300),(float(x+w/2),float(y+h/2)))
        c=cv.resize(c,(112,105),interpolation=cv.INTER_AREA)
        cv.putText(c,str(i),(1,15),0,.46,(0,0,0),1,cv.LINE_AA)
        pics.append(c)
    if not pics: return
    while len(pics)%9:pics.append(np.zeros_like(pics[0]))
    cv.imwrite('v7/'+name+'.jpg',np.vstack([np.hstack(pics[i:i+9]) for i in range(0,len(pics),9)]))
if __name__=='__main__':
    for path in sorted(Path('v7/wan').glob('p*-a.mp4')):
        inspect(path)
