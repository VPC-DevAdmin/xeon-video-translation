import cv2 as cv, numpy as np,glob
for path in sorted(glob.glob('v6/wan/*-a.mp4')):
    name=path.split('/')[-1][:-6]
    cap=cv.VideoCapture(path)
    pics=[]
    rows=[]
    for i in range(81):
        ok,f=cap.read()
        assert ok
        b,g,r=cv.split(f.astype('f'))
        m=(g-np.maximum(b,r)<45).astype('uint8')
        stats=cv.connectedComponentsWithStats(m)[2][1:]
        x,y,w,h,area=max(stats,key=lambda s:s[4],default=[0]*5)
        rows.append([i,x,y,w,h,x+w,y+h,area])
        if i%4==0 and i<80:
            im=cv.resize(f,(124,161) if f.shape[0]>600 else (210,119),interpolation=cv.INTER_AREA)
            cv.putText(im,str(i),(1,14),0,.45,(0,0,0),1)
            pics.append(im)
    cv.imwrite('v6/'+name+'.jpg',np.vstack([np.hstack(pics[i:i+5]) for i in range(0,20,5)]))
    np.savetxt('v6/'+name+'.csv',rows,fmt='%d')
