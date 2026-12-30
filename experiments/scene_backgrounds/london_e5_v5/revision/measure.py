import sys;sys.path.append("v5")
from actors import *
c=Cast()
for t in [4.3,4.4,4.5,4.6,4.68,4.72,4.8,4.88,4.96,5,5.08,5.12,5.2,5.32,5.6,6,7,8,9.7,10.2,10.4,10.6,10.75,10.9,11.3,12.6,13.5]:
 a=c.actor(1,t)[0][:,:,3]
 m=(a>.5).astype('uint8')
 print(t,cv.boundingRect(m)[2:],int(a.sum()),round(cv.distanceTransform(m,2,5).max()*2))
