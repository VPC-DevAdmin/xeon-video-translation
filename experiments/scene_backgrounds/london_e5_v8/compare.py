"""Full views plus frame-locked native-size details. Run from london-e5-05."""
from pathlib import Path
import numpy as np, cv2 as cv, subprocess as sp
cv.setNumThreads(3)
out=Path('v8')
names=['V7b','V8A','V8B','V8C']
labels=['V7b   Control','V8A   Wind','V8B   Wind + leaves','V8C   Wind + leaves + daylight']
def video(k):return str(out/f'London-E5-{k}-H.mp4')
def audio_hash(path):
    return sp.check_output(['ffmpeg','-v','error','-i',str(path),'-map','0:a','-c','copy','-f','hash','-'])
def writer(filename,w,h,audio=False):
    cmd=f'ffmpeg -v error -y -f rawvideo -s {w}x{h} -pix_fmt bgr24 -r 25 -i -'.split()
    if audio:cmd+=['-i',video('V7b'),'-map','0:v','-map','1:a','-c:a','copy']
    return sp.Popen(cmd+'-vf scale=out_color_matrix=bt709 -colorspace bt709 -color_primaries bt709 -color_trc bt709 -c:v libx264 -crf 16 -preset fast -threads 6 -pix_fmt yuv420p -movflags +faststart'.split()+[str(out/filename)],stdin=sp.PIPE)
def label(f,title):
    f=f[:,f.shape[1]-60-cv.getTextSize(title,0,.64,1)[0][0]:] if f.shape[1]>400 else f
    cv.rectangle(f,(14,14),(32+cv.getTextSize(title,0,.64,1)[0][0],51),(29,32,32),-1)
    cv.putText(f,title,(23,39),0,.64,(245,249,251),1,cv.LINE_AA)
def stack(frames):
    return np.vstack([np.hstack(frames[:2]),np.hstack(frames[2:])])
def details(f,k,n):
    parts=[f[:192,136:456],f[852:1044,594:994],f[844:1036,1596:1916],f[300:492,1150:1430]]
    strip=np.full((196,1472,3),24,dtype=np.uint8)
    label(strip,k)
    cv.putText(strip,f'{n/25:.2f} s',(15,171),0,.55,(205,210,225),1,cv.LINE_AA)
    x=136
    for part in parts:
        strip[2:194,x:x+part.shape[1]]=part
        x+=part.shape[1]+4
    return strip
if __name__=='__main__':
    source=audio_hash(out/'new85.mp4')
    caps=[]
    for k in names:
        assert audio_hash(video(k))==source
        c=cv.VideoCapture(video(k))
        assert (c.get(3),c.get(4),c.get(5),c.get(7))==(1920,1080,25,750)
        caps.append(c)
    grid=writer('E5-comparison.mp4',1920,1080,True)
    crops=writer('E5-details.mp4',1472,784)
    metrics=[]; timeline=[]
    for n in range(750):
        fs=[]
        for c in caps:
            ok,f=c.read()
            assert ok
            fs.append(f)
        mini=[cv.resize(f,(960,540),interpolation=cv.INTER_AREA) for f in fs]
        for f,name in zip(mini,labels):label(f,name)
        grid.stdin.write(stack(mini).tobytes())
        close=np.vstack([details(f,k,n) for f,k in zip(fs,names)])
        crops.stdin.write(close.tobytes())
        if n in (125,240,500,551,700):
            cv.imwrite(str(out/f'detail-{n}.jpg'),close)
        if n in (50,215,245,268,375,473,500,555,700,749):
            pic=cv.resize(fs[3],(480,270),interpolation=cv.INTER_AREA)
            label(pic,f'{n/25:.2f}s')
            timeline.append(pic)
        metrics.append([n/25]+[f[y:y+h,x:x+w].mean() for x,y,w,h in [(1220,315,135,114),(650,940,240,120),(1540,155,160,200)] for f in fs])
    assert all(not c.read()[0] for c in caps)
    for p in [grid,crops]:
        p.stdin.close();assert p.wait()==0
    cv.imwrite('v8/timeline.jpg',np.vstack([np.hstack(timeline[i:i+2]) for i in range(0,len(timeline),2)]))
    z=np.array(metrics)
    np.savetxt('v8/levels.csv',z,delimiter=',',header='time,'+','.join(f'{area}_{k}' for area in ['face','paving','wall'] for k in names))
    print('All frames and encoded audio validated.')
    for t in (6,13,20,28):
        print(t,np.round(z[25*t],2))
