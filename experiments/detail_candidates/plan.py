"""Validated, immutable inputs for isolated visual and speech comparisons."""
import hashlib
import json
import math
from pathlib import Path
import re

POLICY='detail-candidate-suite-v1'
KINDS={'visual','index','moss','voice'}


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8<<20),b''):h.update(block)
    return h.hexdigest()


def safe_name(value):
    if not isinstance(value,str) or not re.fullmatch(r'[a-z0-9][a-z0-9_-]{0,63}',value):
        raise ValueError('Use bounded lowercase case and variant names')
    return value


def path_inside(value,root,exists=True):
    p=Path(value)
    if not p.is_absolute():raise ValueError('Use absolute shared-volume paths')
    p=p.resolve();root=Path(root).resolve()
    if p==root or not p.is_relative_to(root):raise ValueError('Path escapes suite jobs root')
    if exists and not p.is_file():raise ValueError('Input file is unavailable: '+str(p))
    return p


def validate(plan,*,check_files=True):
    if plan.get('policy')!=POLICY or plan.get('kind') not in KINDS:raise ValueError('Unsupported suite protocol')
    root=Path(plan['jobs_root'])
    if not root.is_absolute() or root.resolve()==Path('/'):raise ValueError('Use a bounded absolute jobs root')
    out=path_inside(plan['output_dir'],root,False)
    variants=plan['variants'];cases=plan['cases'];kind=plan['kind']
    if not 2<=len(variants)<=4 or not 1<=len(cases)<=32:raise ValueError('Use 2–4 variants and 1–32 cases')
    if len({safe_name(v['id']) for v in variants})!=len(variants):raise ValueError('Duplicate variant names')
    if len({safe_name(c['id']) for c in cases})!=len(cases):raise ValueError('Duplicate case names')
    for v in variants:
        engine=v.get('engine',kind)
        if kind=='voice' and engine not in ('index','moss'):raise ValueError('Voice variants must name index or moss')
        if kind!='voice' and engine!=kind:raise ValueError('Variant engine differs from suite')
        allowed={'seed','source_detail_strength'} if engine=='visual' else {'seed','duration_factor','emotion_strength','emotion_vector'} if engine=='index' else {'seed','style','decoding_profile','target_seconds'}
        if set(v.get('controls',{}))-allowed:raise ValueError('Variant cannot override input paths, identity or timeline')
        seed=v.get('controls',{}).get('seed',42)
        if type(seed)!=int or not 0<=seed<2**31:raise ValueError('Invalid candidate seed')
        if kind=='visual':
            strength=v.get('controls',{}).get('source_detail_strength',0)
            if not isinstance(strength,(int,float)) or not math.isfinite(strength) or not 0<=strength<=.5:raise ValueError('Invalid detail strength')
        controls=v.get('controls',{})
        if engine=='index':
            for key,lo,hi in (('duration_factor',.5,2),('emotion_strength',0,1)):
                value=controls.get(key,1)
                if type(value) not in (int,float) or not math.isfinite(value) or not lo<=value<=hi:raise ValueError('Invalid Index control: '+key)
            vector=controls.get('emotion_vector')
            if vector is not None and (not isinstance(vector,list) or len(vector)!=8 or any(type(x) not in (int,float) or not math.isfinite(x) or not 0<=x<=1 for x in vector)):
                raise ValueError('Invalid Index emotion vector')
        if engine=='moss':
            if controls.get('style','neutral') not in ('neutral','conversational') or controls.get('decoding_profile','baseline') not in ('baseline','controlled','steady'):
                raise ValueError('Invalid MOSS controls')
            target=controls.get('target_seconds')
            if target is not None and (type(target) not in (int,float) or not math.isfinite(target) or not .4<=target<=35):raise ValueError('Invalid MOSS duration')
    if plan.get('baseline_variant') not in {v['id'] for v in variants}:raise ValueError('Specify a baseline variant')
    for c in cases:
        required={'video_path','audio_path'} if kind=='visual' else {'reference_path'}
        paths={k for k in c['payload'] if k.endswith('_path') or k=='face_track_source'}
        if not required<=paths or 'output_path' in paths:raise ValueError('Missing input or mutable output in case')
        if set(c.get('sha256',{}))!=paths:raise ValueError('Every input path needs a content hash')
        for key in paths:
            p=path_inside(c['payload'][key],root,check_files)
            if p==out or p.is_relative_to(out):raise ValueError('Keep immutable inputs outside fresh results')
            checksum=c['sha256'][key]
            if not re.fullmatch('[0-9a-f]{64}',checksum):raise ValueError('Invalid input hash')
            if check_files and digest(p)!=checksum:raise ValueError('Input content changed: '+key)
        if kind=='visual':
            first=c['payload'].get('output_start_frame',0);last=c['payload'].get('output_end_frame')
            if type(first)!=int or type(last)!=int or not 0<=first<last<=450:raise ValueError('Specify exact 25 fps core frames')
        else:
            if not c['payload'].get('text','').strip() or c['payload'].get('language') not in ('en','es'):
                raise ValueError('Speech comparison needs exact text and supported language')
    return plan


def load(path):
    return validate(json.loads(Path(path).read_text()))
