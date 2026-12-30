#!/usr/bin/env bash
# From the project root. Assemble the comparison sheets from the returned stills.
set -eu
SF="$PWD/experiments/scene_backgrounds/san_francisco"
B="$SF/../benchmark"
A="$PWD/artifacts/review/scene-benchmarks/seine-f"
export SF B
cd "${1:-artifacts/review/san-francisco-01}"
PYTHONPATH="$B" python - <<'PY'
from pathlib import Path
import os, json, hashlib
import cv2 as cv, numpy as np
from measure_seine import opening
ref=json.loads((Path(os.environ['B'])/'SeineF.scene.json').read_text())
new = ('SF-D','SF-E','SF-F') if any(Path('SF-'+i).exists() for i in 'DEF') else ()
optics = ('SF-E2','SF-F2','SF-G','SF-H') if Path('SF-E2').exists() else ()
relit = ('SF-G2','SF-H2') if Path('SF-G2').exists() else ()
photos = dict(zip(('SF-I','SF-J','SF-K','SF-L'),('r13.jpg','down.jpg','steps.jpg','r20.jpg'))) if Path('SF-I').exists() else {}
if Path('SF-I2').exists():
    photos['SF-I2']='r13.jpg'
records = {}
for label in ('SF-A','SF-B','SF-C',*new,*optics,*relit,*photos):
    folder=Path(label)
    a=json.loads((folder/'audit.json').read_text())
    assert all(a[k]==ref[k] for k in ('analysis','detail','start','windows','restoration'))
    records[label] = a
    plate = {'SF-D':'SF-B','SF-F':'SF-E','SF-E2':'SF-E','SF-F2':'SF-E','SF-H':'SF-G'}.get(label,label)
    if label in relit:
        plate = 'SF-G'
        first = records[label[:-1]]
        assert all(a[k]==first[k] for k in ('profile','depth_sha256','visitors_sha256','progressive_focus'))
        assert a['neutral_sha256']==hashlib.sha256((Path(os.environ['SF'])/'neutral.png').read_bytes()).hexdigest()
        before = cv.imread(str(Path(label[:-1])/'clean.png'))
        after = cv.imread(str(folder/'clean.png'))
        assert np.array_equal(before[:640], after[:640])
        assert np.array_equal(before[597:664,558:726], after[597:664,558:726])
        # Detect abrupt changes in blue at the two water blend boundaries.
        for col,top,end in ((529,679,696),(742,649,660)):
            roi = np.s_[top:end,col-3:col+4,0]
            delta = after[roi].astype(float) - before[roi]
            assert np.abs(np.diff(delta.mean(axis=0))).max() < 4
        def warm(cap):
            return np.count_nonzero(cap[:,:,2].astype('i')-cap[:,:,0]>12)
        assert warm(after[844:909]) < 0.05 * warm(before[844:909])
    if plate in ('SF-A', 'SF-B'):
        assert a['sign_sha256']==hashlib.sha256((Path(os.environ['SF'])/'sign.png').read_bytes()).hexdigest()
    if label in ('SF-D','SF-F'):
        assert a['rail_sha256']==hashlib.sha256((Path(os.environ['SF'])/'stoop.png').read_bytes()).hexdigest()
        assert all(a[k]==records[plate][k] for k in ('profile','depth_sha256','plate_sha256'))
    if label in optics:
        assert a["progressive_focus"]
    if label in ('SF-E2','SF-F2'):
        first = records[label[:-1]]
        assert all(a[k]==first[k] for k in ('profile','plate_sha256','rail_sha256'))
        assert a['depth_sha256']!=first['depth_sha256']
    if label=='SF-H':
        assert all(a[k]==records['SF-G'][k] for k in ('profile','depth_sha256','plate_image_sha256'))
        assert a["visitors_sha256"]==hashlib.sha256((Path(os.environ["SF"])/"walkers.png").read_bytes()).hexdigest()
    x=a['profile']['x']
    assert a['profile']==dict(ref['profile'],x=x)
    if label in photos:
        if label=='SF-I2':
            assert all(a[k]==records['SF-I'][k] for k in ('profile','plate_image_sha256','depth_sha256'))
        source=Path('scout')/photos[label]
        w,h,left,top=a['photo_crop']
        sh,sw=cv.imread(str(source)).shape[:2]
        assert w*9==h*16 and 0<=left<=sw-w and 0<=top<=sh-h
        assert a['progressive_focus'] and a['profile']['scale']==1
    else:
        source=Path(os.environ['SF'])/(plate+'.png')
    assert a['plate_image_sha256']==hashlib.sha256(source.read_bytes()).hexdigest()
    assert a['stills_24fps']==[0,138,300]
    for t in a['stills_24fps']:
        im=cv.imread(str(folder/f'{t:03d}.png'))
        assert im.shape==(1080,1920,3)
        if label in relit:
            # Exposed concrete to the left of the presenter at all three poses.
            assert warm(im[850:906,:890]) < 20
        if t==0:
            l=im[:,:,::-1]@np.array([.2126,.7152,.0722],np.float32)
            values=opening(l[:,round(x*1.005):])
            print(label, x, {k:round(v,2) for k,v in list(values.items())[:4]})
PY
if [[ -d SF-I2 ]]; then
  ffmpeg -v error -y -i SF-I/000.png -i SF-I2/000.png -filter_complex '[0:v][1:v]hstack,scale=1920:540:flags=lanczos' -frames:v 1 coit-focus.png
fi
if [[ -d SF-I ]]; then
  ffmpeg -v error -y -f image2 -pattern_type glob -i 'SF-[IJKL]/000.png' -vf 'scale=960:540:flags=lanczos,tile=2x2:padding=4:color=white' -frames:v 1 lombard-sites.png
  ffmpeg -v error -y -f image2 -pattern_type glob -i 'SF-[IJKL]/[0-9][0-9][0-9].png' -vf 'scale=640:360:flags=lanczos,tile=3x4:padding=4:color=white' -frames:v 1 lombard-poses.png
fi
if [[ -d SF-G2 ]]; then
  for variant in G H; do
    ffmpeg -v error -y -i SF-$variant/000.png -i SF-${variant}2/000.png -filter_complex '[0:v]crop=992:488:0:462[a];[1:v]crop=992:488:0:462[b];[a][b]vstack' -frames:v 1 "lighting-$variant.png"
  done
  ffmpeg -v error -y -f image2 -pattern_type glob -i 'SF-[GH]2/[0-9][0-9][0-9].png' -vf 'scale=640:360:flags=lanczos,tile=3x2:padding=4:color=white' -frames:v 1 lighting-poses.png
fi
ffmpeg -v error -y -f image2 -pattern_type glob -i 'SF-[ABC]/[0-9][0-9][0-9].png' -vf 'scale=640:360:flags=lanczos,tile=3x3:padding=4:color=white' -frames:v 1 poses.png
if [[ -d SF-D ]]; then
  ffmpeg -v error -y -f image2 -pattern_type glob -i 'SF-[BDEF]/[0-9][0-9][0-9].png' -vf 'scale=640:360:flags=lanczos,tile=3x4:padding=4:color=white' -frames:v 1 depth-poses.png
  ffmpeg -v error -y -f image2 -pattern_type glob -i 'SF-[BDEF]/000.png' -vf 'scale=960:540:flags=lanczos,tile=2x2:padding=4:color=white' -frames:v 1 depth.png
fi
if [[ -d SF-E2 ]]; then
  ffmpeg -v error -y -f image2 -pattern_type glob -i 'SF-[EF]*/000.png' -vf 'scale=960:540:flags=lanczos,tile=2x2:padding=4:color=white' -frames:v 1 focus.png
  ffmpeg -v error -y -i SF-E/000.png -i SF-E2/000.png -filter_complex '[0:v]crop=880:536:20:358[a];[1:v]crop=880:536:20:358[b];[a][b]hstack' -frames:v 1 bend.png
  ffmpeg -v error -y -f image2 -pattern_type glob -i 'SF-[GH]/000.png' -vf 'scale=960:540:flags=lanczos,tile=2x1:padding=4:color=white' -frames:v 1 overlook.png
  ffmpeg -v error -y -f image2 -pattern_type glob -i 'SF-[EF]2/[0-9][0-9][0-9].png' -vf 'scale=640:360:flags=lanczos,tile=3x2:padding=4:color=white' -frames:v 1 focus-poses.png
  ffmpeg -v error -y -f image2 -pattern_type glob -i 'SF-[GH]/[0-9][0-9][0-9].png' -vf 'scale=640:360:flags=lanczos,tile=3x2:padding=4:color=white' -frames:v 1 bridge-poses.png
fi
ffmpeg -v error -y -i "$A/first.png" -i SF-A/000.png -i SF-B/000.png -i SF-C/000.png -filter_complex '[0:v][1:v]hstack[t];[2:v][3:v]hstack[b];[t][b]vstack,scale=1920:1080:flags=lanczos' -frames:v 1 compare.png
ffmpeg -v error -y -i SF-A/clean.png -i SF-A/000.png -i SF-B/clean.png -i SF-B/000.png -filter_complex '[0:v]crop=196:110:464:482,scale=588:330:flags=lanczos[a];[1:v]crop=196:110:462:482,scale=588:330:flags=lanczos[b];[2:v]crop=196:110:464:482,scale=588:330:flags=lanczos[c];[3:v]crop=196:110:462:482,scale=588:330:flags=lanczos[d];[a][b]hstack[t];[c][d]hstack[u];[t][u]vstack' -frames:v 1 signs.png
