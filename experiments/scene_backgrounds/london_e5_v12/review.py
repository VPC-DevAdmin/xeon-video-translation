"""Run locally in london-e5-05 after retrieving motion exports and check PNGs."""
from pathlib import Path
import subprocess as sp
import cv2 as cv
import numpy as np
from compare import review, strip, label, save, d
import verify

cv.setNumThreads(3)
keys=['V11E', *['V12'+letter for letter in 'ABCD'],'V12D2']
paths=[Path('v11/motion/London-E5-V11E.mp4')]+[d/'motion'/f'London-E5-{k}.mp4' for k in keys[1:]]
caps=[cv.VideoCapture(str(p)) for p in paths]
for i in [120,200,320,560]:
    for key in ['V12A','V12C','V12D2']:
        assert np.array_equal(cv.imread(str(d/'check'/f'control-{key}-{i}.png')),cv.imread(f'v11/check/V11E-{i}.png')),(i,key)
for log in ['V12A','V12C','V12D2']:
    lines=(d/'motion'/f'{log}.log').read_text().splitlines()
    for k in {'V12A':keys[1:3],'V12C':keys[3:5],'V12D2':keys[5:]}[log]:
        assert [int(l.split()[1]) for l in lines if l.startswith('change ') and l.split()[2]==k]==list(range(750))
print('12 matched controls and all frame logs verified')

def writer(name,size):
    return sp.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s',size,'-r','25','-i','-','-i',str(paths[0]),
        '-map','0:v','-map','1:a','-vf','scale=out_color_matrix=bt709','-colorspace','bt709','-color_trc','bt709',
        '-color_primaries','bt709','-c:v','libx264','-crf','16','-preset','veryfast','-pix_fmt','yuv420p',
        '-c:a','copy','-movflags','+faststart',str(d/f'{name}.mp4')],stdin=sp.PIPE)

def checks(fs):
    return [cv.GaussianBlur(cv.cvtColor(f[180:1060,900:1800],cv.COLOR_BGR2GRAY),(5,5),1.1) for f in fs]

# Optical flow estimated on V11E alone. Use the same displacement and validity mask
# for all trials. Exclude inconsistent forward/backward mappings and occlusions.
dis=cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_FAST)
xy=np.stack(np.meshgrid(np.arange(900),np.arange(880)),2).astype('f')
def flow(a,b):
    u=dis.calc(cv.resize(a,(450,440)),cv.resize(b,(450,440)),None)
    return 2*cv.resize(u,(900,880))
def project(x,grid):
    return cv.remap(x,grid,None,cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE)

boxes={'hair':(1190,224,1460,325),'face':(1255,326,1405,494),'shoulder':(1480,489,1675,700),
       'sleeve':(948,701,1097,960),'knit':(1070,640,1220,753),'mic':(1250,550,1405,655),
       'hands':(1085,777,1560,1045)}
def residual(cur,prev):
    back=flow(cur[0],prev[0])
    grid=xy+back
    mismatch=back+project(flow(prev[0],cur[0]),grid)
    valid=((mismatch**2).sum(2)<2.25).astype('uint8')
    return [[cv.mean(delta[y-180:b-180,x-900:r-900],mask=valid[y-180:b-180,x-900:r-900])[0]
            for x,y,r,b in boxes.values()] for delta in
            [cv.absdiff(c,project(a,grid)) for c,a in zip(cur,prev)]]

allout=writer('Comparison','1920x720')
pair=writer('Presenter','1920x720')

steps=[]
prev=None
events={120:(1130,210,1490,555),657:(1160,237,1480,552),250:(160,125,724,546),311:(956,726,1166,954),400:(1515,638,1730,966),
        468:(1070,763,1575,1040),668:(1188,207,1469,514)}
samples={i:[] for i in events}
for i in range(750):
    fs=[cap.read()[1] for cap in caps]
    assert all(f is not None and f.shape==(1080,1920,3) for f in fs)
    now=checks(fs)
    if i==0:
        samples_y=[]
    samples_y.append([[q[116:175,398:485].mean(),q[185:221,355:515].mean(),
                       q[487:568,170:300].mean(),q[88:346,10:55].mean()] for q in now])
    if prev is not None:
        steps.append(residual(now,prev))
    prev=now
    tiles=strip([label(cv.resize(f,(640,360),interpolation=cv.INTER_AREA),k) for f,k in zip(fs,keys)])
    allout.stdin.write(tiles.tobytes())
    row=np.vstack([np.hstack([label(fs[j][y:y+360,1016:1656],keys[j]) for j in indices])
                       for y,indices in [(205,(0,4,5)),(535,(0,1,2))]])
    pair.stdin.write(row.tobytes())
    if i in (120,200,250,311,320,400,468,560,668,740):
        save(f'grid-{i}',tiles)
        save(f'pair-{i}',row)
    if i==120:
        review({'V11E':fs[0],'Photo':cv.imread('reference/London-E5-target.png'),**dict(zip(keys[1:],fs[1:]))})
    for n,(x,t,r,b) in events.items():
        if abs(i-n)<=2:
            samples[n].append(np.vstack([label(f[t:b,x:r],k) for f,k in zip(fs,keys)]))
    if i%100==0:
        print('reviewed frame',i,flush=True)
for w in (allout,pair):
    w.stdin.close()
    assert w.wait()==0
for n,cols in samples.items():
    save(f'event-{n}',np.hstack(cols))
a=np.array(steps)
np.savetxt(d/'residual.csv',a.reshape(749,-1),delimiter=',',header=','.join(k+'_'+n for k in keys for n in boxes))
for j,n in enumerate(boxes):
    p=np.percentile(a[:,:,j],95,axis=0)
    print(n,'p95',p.round(3),'delta %',((p/p[0]-1)*100).round(1),'peak',a[:,:,j].argmax(0)+1)

values=np.array(samples_y)
np.savetxt(d/'brightness.csv',values.reshape(750,-1),delimiter=',',header=','.join(k+'_'+n for k in keys for n in ('forehead','eye','knit','wall')))
for j,k in enumerate(keys[1:],1):
    diff=values[:,j]-values[:,0]
    print(k, 'median change for forehead/eyes/knit/wall',np.median(diff,axis=0).round(2),
          'p99 step',np.percentile(np.abs(np.diff(diff,axis=0)),99,axis=0).round(2))
