"""Check the V5 deliverables against V4C at identical 25 fps frame indices."""
import hashlib
import json
from pathlib import Path
import subprocess as sp

import cv2
import numpy as np

base = Path('../kawaguchi-v4')
files = {'V4C': base/'v4-C.mp4', **{'V5'+k:Path(f'v5-{k}.mp4') for k in 'ABC'}}
faces = np.load(base/'inputs/tfull85.npz')['face']
samples = {0,119,255,350,624,839,990,1206,1217}
cv2.setNumThreads(2)


def probe(path):
    streams=json.loads(sp.check_output(['ffprobe','-v','error','-show_streams','-of','json',path]))['streams']
    v,a=streams
    assert (v['width'],v['height'],v['r_frame_rate'],int(v['nb_frames']))==(1920,1080,'25/1',1218)
    for s in (v,a):
        assert float(s['start_time'])==0 and float(s['duration'])==48.72
    payload=sp.check_output(['ffmpeg','-v','error','-i',path,'-vn','-c:a','copy','-f','adts','-'])
    assert payload
    return hashlib.sha256(payload).hexdigest()


def measure(im, i, masks):
    gray = cv2.cvtColor(im,cv2.COLOR_BGR2GRAY).astype(np.float32)
    def detail(x,y,w,h):
        region=gray[y:y+h,x:x+w]
        return float(np.abs(region-cv2.GaussianBlur(region,(0,0),1.5)).mean())
    def mean(pt,offset,w,h):
        x,y=np.rint(pt).astype(int)
        y+=offset
        return float(gray[y-h:y+h,x-w:x+w].mean())
    p=faces[i]
    eyes=[(p[l]+p[r])/2 for l,r in [(33,133),(263,362)]]
    center=np.rint(np.mean(eyes,axis=0)).astype(int)
    result=dict(town=detail(530,452,433,28),fuji=detail(736,301,202,82),
                lawn=detail(500,900,250,100),face=detail(center[0]-63,center[1]-56,126,136),
                forehead=mean(p[10],13,25,10),
                sockets=np.mean([mean(pt,18,14,5) for pt in eyes]),
                eyes=np.mean([mean(pt,0,9,3) for pt in eyes]),
                shoulders=np.mean([gray[602:648,1088:1140],gray[602:648,1460:1512]]))
    for name,idx in masks.items():
        b,g,r=im[550:925,850:1760][idx].astype(np.float32).T
        result[name]=float(np.median(b-(g+r)/2))
    return result


def sleeve_masks(alpha):
    d=cv2.distanceTransform((alpha>150).astype(np.uint8),cv2.DIST_L2,5)[550:925,850:1760]
    y,x=np.indices(d.shape)
    ans={}
    for side,area in [('left',x<230),('right',x>670)]:
        region=area&(y>100)&(y<350)
        ans[side+'_edge']=np.where(region&(d>6)&(d<=20))
        ans[side+'_inner']=np.where(region&(d>36)&(d<=60))
    return ans


def inspect(label,path):
    audio=probe(path)
    alpha=cv2.VideoCapture(str(base/'inputs/parth-alpha-85.mkv'))
    # Decode the whole file, passing only selected RGB frames across the pipe.
    selected=sorted(set(range(0,1218,12)) | samples)
    expr=r'not(mod(n\,12))+'+'+'.join(f'eq(n\\,{i})' for i in sorted(samples))
    vf='select='+expr+',scale=in_color_matrix=bt709:out_range=full,format=bgr24'
    rows=[]
    with sp.Popen(['ffmpeg','-v','error','-xerror','-i',path,'-an','-vf',vf,'-fps_mode','passthrough',
                   '-f','rawvideo','-'],stdout=sp.PIPE) as proc:
        for i in range(1218):
            assert alpha.grab()
            if i not in selected:
                continue
            im=np.frombuffer(proc.stdout.read(1080*1920*3),np.uint8).reshape(1080,1920,3)
            if i in samples:
                assert cv2.imwrite(f'{label}-{i}.png',im)
            if i%12==0:
                ok,a=alpha.retrieve()
                assert ok
                rows.append(measure(im,i,sleeve_masks(a[:,:,0])))
        assert not proc.stdout.read() and proc.wait()==0
    alpha.release()
    avg={k:round(float(np.mean([r[k] for r in rows])),3) for k in rows[0]}
    print(label,avg,flush=True)
    return dict(audio=audio,means=avg)


def panel(label,img):
    out=cv2.copyMakeBorder(img,44,0,0,0,cv2.BORDER_CONSTANT,value=(42,32,21))
    cv2.putText(out,label,(14,29),cv2.FONT_HERSHEY_DUPLEX,.68,(245,245,245),1,cv2.LINE_AA)
    return out


def boards(i):
    frames=[cv2.imread(f'{k}-{i}.png') for k in files]
    names=['V4C   /   Baseline','V5A   /   Focus','V5B   /   Lighting','V5C   /   Sleeve color']
    details=[]
    for title,f in zip(names,frames):
        stack=np.vstack([f[258:502,636:1056], f[217:575,1080:1500],f[672:956,862:1282]])
        details.append(panel(title,stack))
    assert cv2.imwrite(f'details-{i}.png',np.hstack(details))
    views=[panel(title,cv2.resize(f,(864,486),interpolation=cv2.INTER_AREA)) for title,f in zip(names,frames)]
    assert cv2.imwrite(f'all-{i}.jpg',np.vstack([np.hstack(views[:2]),np.hstack(views[2:])]),[1,97])
    if i==624:
        assert cv2.imwrite('details.png',np.hstack(details))
        boxes=[(510,236,700,280),(1050,205,700,460),(862,632,700,360)]
        tiles=[]
        for idx,(x,y,w,h) in enumerate(boxes,1):
            tiles.append(np.hstack([panel(names[j],frames[j][y:y+h,x:x+w]) for j in (0,idx)]))
        assert cv2.imwrite('pairs.png',np.vstack(tiles))


if __name__=='__main__':
    data={k:inspect(k,p) for k,p in files.items()}
    assert len({v['audio'] for v in data.values()})==1
    Path('metrics.json').write_text(json.dumps(data,indent=2))
    for i in (350,624,839):
        boards(i)
