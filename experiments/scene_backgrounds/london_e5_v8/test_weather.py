"""Continuity checks with the actual V7b performances and V8 wind timeline."""
import cv2 as cv, numpy as np
import wind
assert len(wind.time)==750
assert len(wind.extra)+len(wind.e.leaves)==23
ev=np.array([wind.daylight(t) for t in wind.time])
assert ev.min()>=-.1 and ev.max()<=.12 and np.abs(np.diff(ev)).max()<.002
assert np.all(np.diff(wind.phase)>0)
assert np.min(np.diff(wind.phase))>0
# The travelling leaf must be visible on both sides and obscured in the middle.
a=cv.VideoCapture('../../kawaguchi-v4/inputs/parth-alpha-85.mkv')
a.set(1,437+475)
coverage=[]
original=wind.leaf
points=[]
def track(out,j,x,y,*args):
    if j==22:points.append((round(x),round(y-args[-1])))
wind.leaf=track
f=wind.e.base.copy()
for n in range(475,576):
    wind.scatter(f,n/25,True)
    ok,m=a.read()
    assert ok
    x,y=points[-1]
    coverage.append(m[y,x,0])
wind.leaf=original
assert max(coverage[:25])<20 and min(coverage[40:70])>230 and max(coverage[80:])<20
assert all(b[0]>=a[0] for a,b in zip(points,points[1:]))
print('Leaf centre behind presenter at', (475+np.where(np.array(coverage)>128)[0][[0,-1]])/25)
print('EV range',ev.min(),ev.max())
# Compare the active bird regions directly with the accepted flight master.
actors=[np.loadtxt(f'v7b/bird{i}.csv',delimiter=',') for i in range(4)]
caps=[cv.VideoCapture(file) for file in ('v7b/bg.mp4','v8/V7b.mp4','v8/V8A.mp4','v8/V8B.mp4')]
scores=[]
for n in range(275):
    frames=[c.read()[1] for c in caps]
    for j,track in enumerate(actors):
        if n>=len(track) or track[n,-1]<.95:continue
        l,t,r,b=track[n,3:7].astype(int)
        if l<0 or t<0 or r>=1920 or b>=1080:continue
        crops=[f[t:b,l:r].astype('f') for f in frames]
        scores.append([np.abs(im-crops[0]).mean() for im in crops[1:]])
print('V7b source region mean absolute errors',np.mean(scores,axis=0),'max',np.max(scores,axis=0))
assert np.max(np.mean(scores,axis=0))<4
