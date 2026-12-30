import sys;sys.path.append('v5')
from actors import *
c=Cast()
for j in (0,1):
 out=[]
 for t in ((5.12 if j else 4),(10.76 if j else 8.76)):
    for i in range(-5,11):
        a,x,y,_,_=c.actor(j,t+i/25)
        b=(a[:,:,:3]+190*(1-a[:,:,3:])).astype('uint8')[32:168,42:182]
        cv.putText(b,str(i),(3,16),0,.48,(0,0,0),1)
        out.append(b)
 cv.imwrite('v5c/check%d.png'%j,np.vstack([np.hstack(out[k:k+8]) for k in range(0,32,8)]))
