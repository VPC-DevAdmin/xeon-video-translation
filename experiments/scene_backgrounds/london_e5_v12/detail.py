"""Compare retained structure against the real staged material, not generated pixels."""
import cv2 as cv
import numpy as np
from compare import save, label, d, REGIONS

def frame(path):
    cap=cv.VideoCapture(str(path))
    assert cap.set(cv.CAP_PROP_POS_FRAMES,120)
    ok,f=cap.read()
    cap.release()
    assert ok and f.shape==(1080,1920,3)
    return f

source=frame('v8/new85.mp4')
subject=cv.copyMakeBorder(source[:,:-36],0,0,36,0,cv.BORDER_REPLICATE)
plate=frame('v8/V8B.mp4')
frames={'V11E':frame('v11/motion/London-E5-V11E.mp4')}
for k in ['V12A','V12B','V12C','V12D','V12D2']:
    frames[k]=frame(d/'motion'/f'London-E5-{k}.mp4')
photo=cv.resize(cv.imread('reference/London-E5-target.png'),(1920,1080),interpolation=cv.INTER_CUBIC)

def fine(im):
    y=im.astype('f')@np.array([.0722,.7152,.2126],'f')
    return y-cv.GaussianBlur(y,(0,0),1)

layers=[fine(f) for f in [subject,plate,*frames.values()]]
print('1080p high-frequency structure. Input,',*frames)
for n,(x,y,r,b) in REGIONS.items():
    ref=layers[int(n in ('bridge','brick','paving'))]
    regions=[f[y:b,x:r].flatten() for f in [ref,*layers[2:]]]
    print(n,'std',np.round([v.std() for v in regions],2),'correlation',np.round([np.corrcoef(regions[0],v)[0,1] for v in regions[1:]],2))
rows=[]
for x,y in [(1060,640),(1245,540),(1240,591),(1440,820),(797,242)]:
    tiles=[]
    for name,f in [('Input',subject if x>900 else plate),*list(frames.items())[:4],('Photo',photo)]:
        tiles.append(label(cv.resize(f[y:y+150,x:x+193],(386,300),interpolation=cv.INTER_NEAREST),name))
    rows.append(np.hstack(tiles))
save('native-detail',np.vstack(rows))
save('face',np.hstack([label(f[205:573,1180:1500],k) for k,f in [
    ('V11E',frames['V11E']),('V12D',frames['V12D']),('V12D2',frames['V12D2']),('Photo',photo)]]))
