"""Review a fresh 15-second 25Mix source render in the wan-b-25 directory."""
import json
from pathlib import Path
import subprocess as sp
import sys

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from review_wan20 import AUDIO, FF, inspect, read, sha, stream
from wan25_scene import PANES, Y, LATE

JOB = Path('MixFull')
PREV = Path('Mix')
MOVIE = Path('Budapest-25Mix-15s-English.mp4')
ZOOM = Path('Budapest-25Mix-15s-Lighting.mp4')
SHORT = Path('Budapest-25Mix-English.mp4')
STATIC = Path('../wan-b-20/Budapest-19A-English.mp4')


def prepare():
    source = JOB/'Budapest.mp4'
    assert sha(source) == (JOB/'worker.sha256').read_text().split()[0]
    ref = read(PREV/'Budapest.scene.json')
    full = read(JOB/'Budapest.scene.json')
    for k in ('profile','plate_sha256','depth_sha256','start','plate_start',
              'windows','analysis','restoration','detail'):
        assert full[k] == ref[k], k
    assert full['profile']['scale']==1 and full['start']==437
    t = full['treatment']
    assert t['wan25']['trial']=='Mix' and t['wan25']['seconds']==[0,15]
    assert t['wan21']['seconds']==[0,15] and t['wan21']['light']==0
    assert t['wan19']==ref['treatment']['wan19']
    assert read(JOB/'pipeline.json') == {
        **read(PREV/'pipeline.json'), 'worker':'NearTram-B-wan25MixFull'}
    for name in ('face','window','axles','integration','interaction','cars20',
                 'bank20','windows23','quay21'):
        old, new = [np.loadtxt(f/(name+'.csv'),delimiter=',') for f in (PREV, JOB)]
        if name in ('windows23','quay21'):
            assert set(new[:,0]) == set(range(360))
            new = new[(new[:,0]>=96)&(new[:,0]<216)]
        if name == "face":
            # One float32 rounding step is possible in GPU exposure reductions.
            np.testing.assert_array_max_ulp(new[:,:3],old[:,:3],maxulp=1,dtype=np.float32)
            np.testing.assert_array_equal(new[:,3:],0)
        else:
            np.testing.assert_array_equal(new,old,err_msg=name)
    np.testing.assert_array_equal(np.loadtxt(JOB/'frames24.csv'),
                                  ((np.arange(375)+.5)*24/25).astype(int))
    sp.run(FF+['-i',source,'-i',AUDIO,'-map','0:v:0','-map','1:a:0',
               '-map_metadata','-1','-c','copy','-movflags','+faststart',MOVIE],check=True)
    assert stream(MOVIE,'a')==stream(AUDIO,'a')
    assert stream(MOVIE,'v')==stream(source,'v')
    print(MOVIE, inspect(MOVIE), flush=True)


def closeup():
    # Keep the whole shot above two synchronized crops. Avoid extra sharpening.
    labels = Image.new("RGB",(1920,48),"#10161e")
    draw = ImageDraw.Draw(labels)
    font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf",23)
    draw.text((22,10),"Buda Palace and hillside    /    2×",font=font,fill="#edf1f5")
    draw.text((1218,10),"Upper windows    /    4×",font=font,fill="#edf1f5")
    labels.save('lighting_titles.png')
    graph = ('[0:v]split=3[a][b][c];[a]scale=1280:720:flags=lanczos,'
             'pad=1920:720:320:0:color=0x10161e[top];'
             '[b]crop=600:156:0:98,scale=1200:312:flags=bilinear[pal];'
             '[c]crop=180:78:578:94,scale=720:312:flags=bilinear[win];'
             '[pal][win]hstack=2[bottom];[1:v]format=yuv420p[bar];'
             '[top][bar][bottom]vstack=3:shortest=1,setsar=1[out]')
    sp.run(FF+['-i',MOVIE,'-framerate','24','-loop','1','-i','lighting_titles.png',
               '-filter_complex',graph,'-map','[out]','-map','0:a','-c:a','copy','-t','15',
               '-c:v','libx264','-crf','13','-preset','veryfast','-pix_fmt','yuv420p',
               '-colorspace','bt709','-color_trc','bt709','-color_primaries','bt709',
               '-movflags','+faststart',ZOOM],check=True)
    print(ZOOM, inspect(ZOOM), flush=True)


def analyze():
    # Locate the upper right source on a steady-light control, never on
    # the treatment itself. Sample at matched times, including the recovery.
    scene, fixed, short = [cv.VideoCapture(str(p)) for p in (MOVIE,STATIC,SHORT)]
    profiles, groups, overlap = [], [], []
    stills = []
    for n in range(360):
        ok,frame=scene.read()
        assert ok
        ok,control=fixed.read()
        assert ok
        if n in (24,72,144,208,248,306,350):
            stills.append(frame.copy())
        if 96 <= n < 216:
            ok,clip=short.read()
            assert ok
            delta=cv.absdiff(frame[:260,:732],clip[:260,:732])
            overlap.append([delta.mean(),delta[120:141,697:715].mean()])
        if n<72:
            continue
        ref=cv.cvtColor(control[:265,:745],cv.COLOR_BGR2GRAY)
        if n==72:
            # Use a fixed source per window, then follow subpixel movement
            # on a steady control. Never reselect a peak as the room dims.
            centers=[]
            for x,y,*_ in PANES:
                patch=ref[y-9:y+8,x-10:x+7]
                _,_,_,(px,py)=cv.minMaxLoc(cv.GaussianBlur(patch,(7,7),1.65))
                centers.append([x+px-10,y+py-9])
            origins=np.array(centers,dtype="f")
            stationary=ref
        tracks,ok,_=cv.calcOpticalFlowPyrLK(stationary,ref,origins,None,
                                            winSize=(39,39),maxLevel=1)
        assert ok.all()
        pos=np.array(tracks)
        # Bilinear sampling through partial-pixel shifts.
        cores=[]
        for cx,cy in pos:
            sample=cv.getRectSubPix(frame,(29,7),(float(cx),float(cy)))
            cores.append(sample[:,11:18,::-1].mean((0,1)))
        assert PANES[-1][:2] == (710,134)
        profiles.append(sample[:,:,::-1].mean(0))
        groups.append(cores)
    for c in scene,fixed,short:
        c.release()
    assert len(overlap)==120
    luma=np.array(profiles)@Y
    core=luma[:,12:17].mean(1)
    rim=luma[:,22:25].mean(1)
    rebound=(luma[:,22:25].max(1)-luma[:,16:21].min(1)).clip(0)
    levels=np.array(groups)@Y
    late=levels[144:]
    active=[i for i,p in enumerate(PANES) if p[:2] in LATE]
    span=np.percentile(late[:,active],95,axis=0)-np.percentile(late[:,active],5,axis=0)
    stats={
        'right_core_at_4_8.67_11_14s':[core[n-72] for n in (96,208,264,336)],
        'min_core_over_rim':(core-rim).min(),
        'max_rim_rebound':rebound.max(),
        'max_core_step':abs(np.diff(core)).max(),
        'max_step_17_openings':abs(np.diff(levels,axis=0)).max(),
        'p99_step_17_openings':np.percentile(abs(np.diff(levels,axis=0)),99),
        'late_p95_minus_p05':span,
        'late_median_span':np.median(span),
        'overlap_mae_palace_window':np.mean(overlap,0)}
    stats={k:np.round(v,2).tolist() for k,v in stats.items()}
    print(stats,flush=True)
    Path('full_lighting.json').write_text(json.dumps(stats,indent=2))
    np.savez('full_samples.npz',profiles=profiles,groups=groups)
    for i, f in enumerate(stills):
        cv.imwrite(f'full-{i}.png',f)
    assert (core-rim).min()>0 and rebound.max()<5


if __name__=='__main__':
    for task in sys.argv[1:] or ['prepare','analyze','closeup']:
        {'prepare':prepare,'analyze':analyze,'closeup':closeup}[task]()
