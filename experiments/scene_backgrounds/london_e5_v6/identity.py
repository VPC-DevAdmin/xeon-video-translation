"""Compare rendered frames to native Wan inputs, with equal-scale crops per row."""
import numpy as np
import cv2 as cv

def frames(path,indices):
    cap=cv.VideoCapture(path)
    result={}
    for i in range(max(indices)+1):
        if not cap.grab(): raise ValueError((path,i))
        if i in indices: result[i]=cap.retrieve()[1]
    cap.release()
    return result
rail=[150,160,163,164,165,170]
drop=[243,248,250,252,254,257,260,265,269,271,273,277]
final=frames('v6/London-E5-V6.mp4',rail+drop)
def source(n):
    if n<165:return 't4',n-84
    if n<=170:return 't3',n-165
    return 't1',n-212
raw={}
for k in ('t4','t3','t1'):
    ids=[i for a,i in map(source,rail+drop) if a==k]
    raw[k]=frames('v6/wan/'+k+'-a.mp4',ids)
def tile(f,x,y,w,label):
    p=cv.getRectSubPix(f,(w,round(.8*w)),(float(x),float(y)))
    out=np.full((190,200,3),27,np.uint8)
    out[30:]=cv.resize(p,(200,160))
    cv.putText(out,label,(8,21),0,.53,(245,245,245),1,cv.LINE_AA)
    return out
def pair(indices):
    a=[];b=[]
    for n in indices:
        k,i=source(n)
        x,y,w,h=np.loadtxt('v6/'+k+'.csv')[i,1:5]
        if k=='t1':
            x+=w/2;y+=h/2
            X,Y=493+.76*(x-194),555+.76*(y-188)
            size=300
        else:
            X,Y=655,511
            x,y=(680,395) if k=='t4' else (174,135)
            size=240
        a.append(tile(final[n],X,Y,round(size*(.76 if k=='t1' else .645)),f'V6   {n/25:.2f} s'))
        b.append(tile(raw[k][i],x,y,size,f'Wan   {k} / {i}'))
    return np.vstack((np.hstack(a),np.hstack(b)))
cv.imwrite('v6/rail-identity.jpg',pair(rail))
cv.imwrite('v6/drop-identity.jpg',np.vstack([pair(drop[:6]),pair(drop[6:])]))
