"""Confirm that all four exports carry the approved flock, accounting for the presenter."""
import cv2 as cv,numpy as np
from compare import names,video
tracks=[np.loadtxt(f'v7b/bird{j}.csv',delimiter=',') for j in range(4)]
caps=[cv.VideoCapture(p) for p in ['v7b/London-E5-V7b-H.mp4',*map(video,names)]]
scores=[[] for _ in tracks]
sheets=[]
for n in range(280):
    for c in caps:assert c.grab()
    if n%4 and not 228<=n<=267:continue
    fs=[c.retrieve()[1] for c in caps]
    if n in (172,244,252,276):
        sheets.append(np.hstack([cv.resize(f,(384,216),interpolation=cv.INTER_AREA) for f in fs]))
    for j,track in enumerate(tracks):
        if n>=len(track) or track[n,-1]<.99:continue
        l,t,r,b=track[n,3:7].astype(int)
        if l<0 or t<0 or r>=1920 or b>=1080:continue
        a=[cv.cvtColor(f[t:b,l:r],cv.COLOR_BGR2GRAY).astype('f') for f in fs]
        scores[j].append([cv.matchTemplate(im,a[0],cv.TM_CCOEFF_NORMED)[0,0] for im in a[1:]])
cv.imwrite('v8/flight-check.jpg',np.vstack(sheets))
for j,data in enumerate(scores):
    print(j,'median silhouette crop correlation',np.median(data,axis=0),'minimum',np.min(data,axis=0))
    assert np.min(np.median(data,axis=0))>.85
