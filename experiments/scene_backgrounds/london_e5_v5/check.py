import cv2 as cv,numpy as np,sys
cap=cv.VideoCapture(sys.argv[1])
sets=[([3.28,3.8,4.2,4.75,5.3,6.3,7.8,8.15,8.5,8.8,9.3,9.7,10.2,10.55,10.8,11.7,12.45,13.7,14.5,14.95],(320,438,620,565)),([4.3,4.94,5.4,6.04,6.74,7.4,7.92,8.6],(340,430,380,164)),([9.2,10.83,11.15,11.53,12.14,12.55,13.38,13.73,14.12,14.65],(640,786,300,202))]
a=[[] for _ in sets]
for i in range(375):
 ok,f=cap.read()
 assert ok
 for j,(times,(x,y,w,h)) in enumerate(sets):
    if i in [round(u*25) for u in times]:
        im=f[y:y+h,x:x+w].copy()
        if j==0:im=cv.resize(im,(310,282))
        cv.putText(im,'%.2f'%(i/25),(6,20),0,.5,(255,255,255),1)
        a[j].append(im)
for j,imgs in enumerate(a):
    k=5 if not j else 2
    cv.imwrite('v5/check%d.jpg'%j,np.vstack([np.hstack(imgs[i:i+k]) for i in range(0,len(imgs),k)]))
