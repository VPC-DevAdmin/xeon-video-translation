import numpy as np,cv2 as cv,glob
def read(k):
    c=cv.VideoCapture('v5/wan/'+k+'-a.mp4')
    fs=[]
    for i in range(81):
        ok,f=c.read()
        assert ok,(k,i)
        fs.append(f)
    return fs
def key(f):
    b,g,r=cv.split(f.astype('f'))
    spill=g-np.maximum(b,r)
    return np.clip((72-spill)/55,0,1)
if __name__=='__main__':
 for path in sorted(glob.glob('v5/wan/*-a.mp4')):
    name=path.split('/')[-1][:-6]
    frames=read(name); images=[]
    rows=[]
    for i,f in enumerate(frames):
        a=key(f)
        m=(a>.5).astype('uint8')
        x,y,w,h=cv.boundingRect(m)
        stats=cv.connectedComponentsWithStats(m)[2]
        if len(stats)>1:
            big=stats[1:][np.argmax(stats[1:,4])]
            rows.append([i,*big])
        if i%5==0:
            im=cv.resize(f,(208,117),interpolation=cv.INTER_AREA)
            cv.putText(im,str(i),(5,18),0,.5,(255,255,255),1)
            images.append(im)
    cv.imwrite('v5/'+name+'.jpg',np.vstack([np.hstack(images[i:i+4]) for i in range(0,16,4)]))
    np.savetxt('v5/'+name+'.csv',rows,fmt='%d')
