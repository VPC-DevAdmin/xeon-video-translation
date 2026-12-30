"""Review the independent whole-subject test against the locked control."""
from audit import inspect, panel, probe, base, samples
from pathlib import Path
import cv2
import numpy as np
import json

summary = inspect('V5X','v5-X.mp4')
assert summary['audio']==probe(base/'v4-C.mp4')
Path('balance.json').write_text(json.dumps(summary,indent=2))
for i in (350,624,839):
    frames=[cv2.imread(f'{k}-{i}.png') for k in ('V4C','V5A','V5B','V5X')]
    names=['V4C   /   Baseline','V5A   /   Focus only','V5B   /   Local light','V5X   /   Whole-subject light']
    views=[panel(t,cv2.resize(f,(864,486),interpolation=cv2.INTER_AREA)) for t,f in zip(names,frames)]
    cv2.imwrite(f'lighting-{i}.jpg',np.vstack([np.hstack(views[:2]),np.hstack(views[2:])]),[1,97])
    cv2.imwrite(f'faces-{i}.png',np.hstack([panel(t,f[210:650,1075:1515]) for t,f in zip(names,frames)]))
# Keep both complete compositions in view.
pairs=[]
for i in (350,839):
    pair=[]
    for k,t in [('V4C','V4C   /   Baseline'),('V5X','V5X   /   Whole-subject light')]:
        f=cv2.imread(f'{k}-{i}.png')
        pair.append(panel(t,cv2.resize(f,(896,504),interpolation=cv2.INTER_AREA)))
    pairs.append(np.hstack(pair))
cv2.imwrite('balance.jpg',np.vstack(pairs),[1,97])
