"""Check for cropped sources, premature disappearances and visibility in the shot."""
from actors import Cast
from collections import defaultdict
import numpy as np
import cv2 as cv
cast=Cast()
cap=cv.VideoCapture('../../kawaguchi-v4/inputs/parth-alpha-85.mkv')
cap.set(1,437)
logs=defaultdict(list)
for n in range(375):
    ok,matte=cap.read()
    assert ok
    for j in range(4):
        spec=cast.sample(j,n)
        if spec is None:continue
        key,i,ax,ay,x,y,k,side,sy,size=spec
        p,x0,y0=cast.sprite(key,i,j)
        bx,by,w,h,count=cast.bounds[key][i]
        assert count>100 and min(bx,by)>0 and bx+w < (800 if key in (7,8,9) else 864) and by+h < (512 if key in (7,8,9) else 576)
        u,v=np.where(p[:,:,3]>.5)
        xs=np.rint(x+side*k*(x0+v-ax)).astype(int)
        ys=np.rint(y+k*(y0+u-ay)).astype(int)
        onscreen=(xs>=0)&(xs<1920)&(ys>=0)&(ys<1080)
        visible=(matte[ys[onscreen],xs[onscreen],0]<128).sum()/len(xs)
        logs[j].append((n,key,i,xs.min(),ys.min(),xs.max(),ys.max(),visible))
for j,values in logs.items():
    print(j,'first and last visible',*[v[0] for v in (next(v for v in values if v[-1]>0),next(v for v in values[::-1] if v[-1]>0))],'last sampled',values[-1])
    assert values[-1][-1]==0
    np.savetxt(f'v7b/bird{j}.csv',values,fmt='%d,%d,%d,%d,%d,%d,%d,%.4f',header='frame,take,source,left,top,right,bottom,visible_fraction')
# Conservative screen-space review. Approximate rail top at x=0 and x=770.
for j in range(3):
    track=np.asarray(logs[j])
    clear=track[:,6] < 582-.061*track[:,5]-8
    assert clear.any()
    first=np.flatnonzero(clear)[0]
    assert clear[first:].all() and track[first,3]>400
    print(j,'above rail at frame',int(track[first,0]))
right=np.asarray(logs[3])[cast.marks[3][4]:]
assert right[:,5].max()<1840 and right[-1,6]<0
assert right[right[:,4]<165,5].max()<1710
