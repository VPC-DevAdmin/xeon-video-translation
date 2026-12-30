"""Crown edge widths and sleeve color on identical displayed frames (BT.709)."""
import json
import cv2
import numpy as np
from audit import FACES, SAMPLES, row


def width(frame, x, top):
    # Source blue wall and sky both have greater blue than the hair.
    # Normalise against local values on each side, not an absolute threshold.
    strip = frame[top-20:top+20,x-35:x+35,0].astype(float)
    outside = strip[:6].mean(axis=0)
    inside = strip[-6:].mean(axis=0)
    ok = outside-inside > 45
    if ok.sum()<15:
        return None
    curve = (outside[ok] - strip[:,ok]) / (outside[ok] - inside[ok])
    def cross(q):
        k = np.argmax(curve>=q, axis=0)
        idx = np.arange(len(k))
        a,b = curve[k-1,idx],curve[k,idx]
        return k-1+(q-a)/np.maximum(.001,b-a)
    return float(np.median(cross(.9)-cross(.1)))


results = {}
variants=['V3','V4A','V4B','V4C','V4D']
for i in sorted(SAMPLES):
    x,y = np.round(FACES[i,[33,263]].mean(0)).astype(int)
    cap=cv2.VideoCapture('inputs/parth-alpha-85.mkv')
    cap.set(cv2.CAP_PROP_POS_FRAMES,i)
    ok, matte=cap.read()
    assert ok
    cap.release()
    alpha=matte[:,:,0]
    top=int(np.where(alpha[:,x]>128)[0][0])
    yy,xx=np.indices(alpha.shape)
    ring=((alpha>245)&(cv2.erode(alpha,np.ones((27,27),np.uint8))<100)
          &(yy>670)&(yy<900)&(xx<x-220))
    keys=(['scaled'] if i==624 else [])+variants
    paths=[f'{label}-{i}.png' for label in keys]
    metrics={}
    for key,path in zip(keys,paths):
        img=cv2.imread(path)
        b,g,r=img[ring].astype(float).T
        metrics[key]=[width(img,x,top),float(np.median(b-(g+r)/2))]
    results[i]=metrics
    if i==624:
        boxes=[(x-108,top-33,216,99)]*len(paths)
        crown=row(['Input 85%']+variants,boxes,paths,1.35)
        sleeve=row(['Input 85%']+variants,[(880,767,216,182)]*len(paths),paths,1.35)
        cv2.imwrite('edges.png',np.vstack([crown,sleeve]))
for key in variants:
    measurements=np.array([m[key] for m in results.values()],float)
    print(key,'median crown width and sleeve blue excess',np.nanmedian(measurements,axis=0))
print('624',results[624])
with open('edges.json','w') as f:
    json.dump(results,f,indent=2)
