"""Run from wan-b-26 next to the 25Mix full take. Keep the key separate."""
import json
import secrets
import shutil
import subprocess as sp
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from review_wan20 import FF, read, sha, stream
from review_wan21 import check
from wan26_scene import SD, PARENT26

BASE = Path('../wan-b-25/MixFull')
MASTER = BASE.parent / 'Budapest-25Mix-15s-English.mp4'
KEY = Path('key.json')
OUTPUT = [Path(f'Budapest-{i}.mp4') for i in range(1,6)]
# 224x100 -> 448x200. Each pane shows an exact 2x copy of decoded pixels.
CROPS = [(790,68), (786,124), (544,94), (16,474)]
TITLES = ['Hairline', 'Forehead', 'Hillside windows', 'Iron post']


def prepare():
    ref=read(BASE/'Budapest.scene.json')
    if not KEY.exists():
        order=list(SD)
        secrets.SystemRandom().shuffle(order)
        KEY.write_text(json.dumps(order))
    order=read(KEY)
    assert sorted(order)==sorted(SD)
    sp.run(FF+['-ss','7','-i',MASTER,'-map','0:a','-t','5','-c:a','aac',
               '-b:a','192k','-map_metadata','-1','excerpt.m4a'],check=True)
    audio=stream('excerpt.m4a','a')
    for k in SD:
        job=Path(k)
        src=job/'Budapest.mp4'
        assert sha(src)==(job/'worker.sha256').read_text().split()[0]
        scene=read(job/'Budapest.scene.json')
        for f in ('analysis','profile','start','plate_start','windows','restoration',
                  'plate_sha256','depth_sha256','detail'):
            assert ref[f]==scene[f], (k,f)
        tr=scene['treatment']
        assert tr['baseline']==PARENT26 and scene['profile']['scale']==1.
        assert tr['wan26']['extra_luma_sd']==SD[k] and tr['wan26']['seconds']==[7,12]
        assert tr['name']=='NearTram-B-wan26'+k
        for f in ('wan19','wan20','wan21','wan23','wan24','wan25'):
            assert tr[f]==ref['treatment'][f]
        assert read(job/'pipeline.json')=={**read(BASE/'pipeline.json'),'worker':tr['name']}
        for f in ('window','axles','face','interaction','integration','cars20','quay21',
                  'bank20','windows23','frames24'):
            a,b=[np.loadtxt(d/(f+'.csv'),delimiter=',') for d in (BASE,job)]
            if f=='face':
                np.testing.assert_allclose(a,b,rtol=0,atol=1e-6)
                np.testing.assert_array_equal(b[:,3:],0.)
            else:
                np.testing.assert_array_equal(a,b,err_msg=f)
    for out,k in zip(OUTPUT,order,strict=True):
        src=Path(k)/'Budapest.mp4'
        sp.run(FF+['-i',src,'-i','excerpt.m4a','-map','0:v:0','-map','1:a:0','-c','copy',
                   '-map_metadata','-1','-movflags','+faststart',out],check=True)
        check(out)
        assert stream(out,'a')==audio and stream(out,'v')==stream(src,'v')
    shutil.copyfile(Path(__file__).with_name('wan26_blind.html'),'index.html')


def crops():
    bg=Image.new('RGB',(1920,1080),'#10161e')
    d=ImageDraw.Draw(bg)
    path='/System/Library/Fonts/Supplemental/Arial Bold.ttf'
    font=ImageFont.truetype(path,26)
    for j,label in enumerate(TITLES):
        d.text((312+456*j,33),label,font=font,fill='#def0f1',anchor='mm')
    for j in range(5):
        d.text((44,160+204*j),f'#{j+1}',font=font,fill='#b3e6d7',anchor='mm')
    bg=np.ascontiguousarray(np.asarray(bg)[:,:,::-1])
    captures=[cv.VideoCapture(str(v)) for v in OUTPUT]
    name='Budapest-200pct.mp4'
    with sp.Popen(FF+['-f','rawvideo','-pix_fmt','bgr24','-s','1920x1080','-r','24',
                    '-i','-','-i','excerpt.m4a','-c:a','copy','-vf',
                    'scale=out_color_matrix=bt709:out_range=tv,format=yuv420p',
                    '-c:v','libx264','-crf','8','-preset','veryfast','-tune','grain',
                    '-colorspace','bt709','-color_trc','bt709','-color_primaries','bt709',
                    '-movflags','+faststart',name],stdin=sp.PIPE) as proc:
        for n in range(120):
            for j,c in enumerate(captures):
                ok,f=c.read()
                assert ok
                top=60+204*j
                for col,(x,y) in enumerate(CROPS):
                    start=88+456*col
                    patch=f[y:y+100,x:x+224]
                    bg[top:top+200,start:start+448]=cv.resize(patch,(448,200),interpolation=cv.INTER_NEAREST)
            if n in (12,40,60,106):
                cv.imwrite(f'2x-frame-{n}.png',bg)
            proc.stdin.write(bg.tobytes())
        proc.stdin.close()
        assert proc.wait()==0
    for c in captures:
        c.release()
    check(name)


def metrics():
    # Native limited-range Y. No RGB conversion and no resizing. Matched
    # integer forehead locations from the unchanged full take.
    centers=np.load(BASE.parent/'grain-check/CLIP.npz')['centers'][168:288,:2].astype(int)
    positions={'sky':(393,54,96,38),'ledge':(322,1022,100,36),
               'bank':(1386,194,80,36),'hillside':(747,190,54,36),
               'pavement':(1600,1059,122,22),'forehead':(0,0,36,20)}
    tracks=[]
    report=[]
    for video in OUTPUT:
        raw=sp.check_output(FF+['-i',video,'-vf','extractplanes=y','-f','rawvideo','-pix_fmt','gray','-'])
        frames=np.frombuffer(raw,np.uint8).reshape(120,1080,1920)
        tracks.append(np.stack([frames[i,y-24:y+120,x-48:x+48]
                                for i,(x,y) in enumerate(centers)]))
        stats={}
        for region,(x,y,w,h) in positions.items():
            arr=[]
            for n,frame in enumerate(frames):
                if region=='forehead':
                    x,y=centers[n]
                arr.append(frame[y-h//2:y+h//2,x-w//2:x+w//2])
            p=np.asarray(arr,dtype='f')
            band=(p[:,1:,1:]+p[:,:-1,:-1]-p[:,1:,:-1]-p[:,:-1,1:])/2
            sd=np.diff(band,axis=0).std(axis=(1,2))/np.sqrt(2)
            stats[region]=round(float(np.median(sd)),3)
        report.append(stats)
    delta=[]
    for a in tracks:
        delta.append([float(cv.absdiff(a,b).mean()) for b in tracks])
    Path('face-pairs.json').write_text(json.dumps(delta))
    Path('blind-metrics.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':
    for fn in sys.argv[1:] or ['prepare','crops','metrics']:
        {'prepare':prepare,'crops':crops,'metrics':metrics}[fn]()
