import numpy as np,cv2 as cv
for k,start in [(1,42),(3,41),(2,31),(5,8),(4,7)]:
 c=cv.VideoCapture(f'v6/wan/t{k}-a.mp4')
 c.set(1,start)
 pics=[]
 for i in range(start,start+18):
    ok,f=c.read()
    x,y,w,h=np.loadtxt(f'v6/t{k}.csv',dtype=int)[i,1:5]
    x=max(0,x+w//2-120);y=max(0,min(y+h//2-120,len(f)-240))
    crop=cv.resize(f[y:y+240,x:x+240],(132,132))
    cv.putText(crop,str(i),(2,15),0,.45,(0,0,0),1)
    pics.append(crop)
 cv.imwrite(f'v6/detail{k}.jpg',np.vstack([np.hstack(pics[i:i+6]) for i in range(0,18,6)]))
