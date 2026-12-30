"""Matched-scale crops from the encoded shot following each bird at lift-off."""
import cv2 as cv
import numpy as np
from actors import Cast
frames={}
cap=cv.VideoCapture('v7b/London-E5-V7b-H.mp4')
for i in range(265):
    assert cap.grab()
    if 215<=i or i in (105,116,125,137,156,170):
        frames[i]=cap.retrieve()[1]
rows=[]
for j in (2,0,1,3):
    lift=Cast.marks[j][4]
    data=np.loadtxt('v7b/bird%d.csv'%j,delimiter=',')
    row=[]
    for d in [-6,-2,-1,0,1,2,3,4,5,7,10,13]:
        i=lift+d
        if i>=len(data):
            row.append(np.zeros((128,142,3),np.uint8))
            continue
        _,_,_,l,t,r,b,_=data[i]
        x,y=int(np.clip((l+r)/2,71,1849)),int((t+b)/2)
        p=frames[i][y-64:y+64,x-71:x+71].copy()
        cv.putText(p,'%.2f'%(i/25),(3,14),0,.4,(255,255,255),1,cv.LINE_AA)
        row.append(p)
    rows.append(np.hstack(row))
cv.imwrite('v7b/launches.jpg',np.vstack(rows))
cv.imwrite('v7b/emergence.jpg',np.hstack([frames[i][765:915,1590:1830] for i in (105,116,125,137,156,170)]))
