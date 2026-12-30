"""Compare final encoded frames to the original V4C stills."""
import cv2 as cv
import numpy as np
from pathlib import Path
import shutil
root = Path('r4/half')
dest = root/'stills'
dest.mkdir(exist_ok=True)
original = cv.VideoCapture('r4/E5-C.mp4')
half = cv.VideoCapture(str(root/'E5-H.mp4'))
def label(im,title):
    bar = np.full((40,im.shape[1],3),(38,32,27),np.uint8)
    cv.putText(bar,title,(14,27),cv.FONT_HERSHEY_SIMPLEX,.61,(248,244,240),1,cv.LINE_AA)
    return np.vstack([bar, im])
def pair(a,b,t):
    return np.hstack([label(a,'V4C   /   Original     '+t),label(b,'V4C   /   Half grain     '+t)])
rows=[]
for i in range(125):
    a,b = [cap.read()[1] for cap in (original,half)]
    assert a.shape == b.shape == (1080,1920,3)
    n=i+562
    if n not in (587,624,666): continue
    ref = Path('r4/stills')/f'V4C-{n}.png'
    assert np.array_equal(cv.imread(str(ref)),a)
    shutil.copy(ref,dest)
    cv.imwrite(str(dest/f'Half-{n}.png'),b)
    t=f'{n/25:.2f} s'
    rows.append(pair(a[238:568,1094:1514], b[238:568,1094:1514],t))
    cv.imwrite(str(dest/f'portrait-{n}.png'),pair(a[200:,860:1740],b[200:,860:1740],t))
    cv.imwrite(str(dest/f'scene-{n}.png'),pair(*[cv.resize(x,(832,468),interpolation=cv.INTER_AREA) for x in (a,b)], t))
    # Measure high-frequency detail in a flat area of the forehead, including
    # source texture and codec effects. This is not the added noise alone.
    for x in (a,b):
        f=cv.cvtColor(x,cv.COLOR_BGR2GRAY).astype('f')
        r=f-cv.GaussianBlur(f,(0,0),1)
        print(n,'forehead residual SD', round(float(r[319:346,1250:1340].std()),2))
cv.imwrite(str(dest/'faces.png'),np.vstack(rows))
viewer = Path(__file__).with_name('compare.html').read_text()
viewer = '\n'.join(line for line in viewer.splitlines() if not line.startswith('<button data-v='))
viewer = viewer.replace("let key='V4C'", "let key='Half'").replace('V3','V4C')
viewer = viewer.replace('Show treatment','Show half grain').replace('textContent=key',"textContent='Half facial grain'")
viewer = viewer.replace('<option value="face">','<option value="face" selected>').replace('value="66"', 'value="50"')
(dest/'compare.html').write_text(viewer)
