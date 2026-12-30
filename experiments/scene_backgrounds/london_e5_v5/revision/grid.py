import cv2 as c,numpy as n,sys
v=c.VideoCapture(sys.argv[1])
rows=[[],[],[]]
for i in range(375):
 ok,f=v.read()
 if not ok:break
 for j,(start,x,y) in enumerate([(124,440,560),(265,725,955),(309,725,955)]):
    if start<=i<start+12:
        z=f[y-105:y+15,x-82:x+78].copy()
        c.putText(z,str(i),(1,16),0,.45,(255,255,255),1)
        rows[j].append(z)
c.imwrite(sys.argv[2],n.vstack([n.hstack(r[k:k+6]) for r in rows for k in [0,6]]))
