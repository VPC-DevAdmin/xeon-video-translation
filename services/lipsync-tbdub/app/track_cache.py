"""Read content-addressed face geometry without loading a second renderer.

Only metadata is read on the host. Detector inference remains with the CUDA
tracking service on cache misses. Schema and rounding match its public API.
"""
import hashlib
import json
from pathlib import Path
VERSION='insightface-buffalo_l-identities-v1'


def read(root, source_sha256, smooth=5):
    import numpy as np
    key=hashlib.sha256(f'{source_sha256}|{VERSION}|fps=25|smooth={smooth}'.encode()).hexdigest()
    path=Path(root)/'cache/latentsync_identities'/f'{key}.npz'
    if not path.is_file():return None
    try:
        with np.load(path,allow_pickle=False) as data:
            if str(data['version'])!=VERSION:return None
            count,frames=int(data['count']),int(data['frames'])
            if not 1<=count<=16 or frames<1:return None
            meta=json.loads(str(data['meta']))
            if len(meta['presence'])!=count or len(meta['centers'])!=count:return None
            landmarks=[];visible=[];mouth=[]
            def clean(a):return [None if not np.isfinite(v) else round(float(v),4) for v in a]
            for i in range(count):
                l,v,m=data[f'landmarks_{i}'],data[f'visible_{i}'],data[f'mouth_{i}']
                if l.shape!=(frames,3,2) or v.shape!=(frames,) or m.shape!=(frames,) or not np.isfinite(l).all() or not np.isfinite(v).all():return None
                landmarks.append(l.round(3).tolist());visible.append(clean(v));mouth.append(clean(m))
            return {'status':'ok','fps':25,'frames':frames,'landmarks':landmarks,'visible':visible,'mouth':mouth,
                'people':[{'id':i,'presence':round(meta['presence'][i],4),
                    'center':[round(c,1) for c in meta['centers'][i]]} for i in range(count)],
                'build':meta,'seconds':0.,'geometry_cache':{'source_sha256':source_sha256,'policy':VERSION,'inference_skipped':True}}
    except (OSError,ValueError,KeyError,TypeError):return None
