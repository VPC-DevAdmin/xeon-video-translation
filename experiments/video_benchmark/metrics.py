"""Raw THEval-derived measurements; missing observations never become passes.

THEval (Apache-2.0), cfe23fe1804c29bbc1b84fe6eeb2cd94c24098f5.
The adapter changes tracking/preprocessing, so results are not leaderboard scores.
"""
from __future__ import annotations
import hashlib
import math
from pathlib import Path
import numpy as np

THEVAL_REVISION = 'cfe23fe1804c29bbc1b84fe6eeb2cd94c24098f5'
FACEX_REVISION = '10fe8291f8a64e2ca1daf938e3e0007bd860303b'
FACEX_WEIGHTS_REVISION = 'fd12148d0b1949bb98602544d4b257f42eef774d'
POLICY = 'translation-theval-adapter-v1'
NAMES = ('global_aesthetic', 'mouth_quality', 'face_quality', 'lip_dynamics',
         'head_motion_dynamics', 'eyebrow_dynamics', 'silent_lip_stability', 'lip_sync')
LIPS = [0,13,14,17,37,39,40,61,78,80,81,82,84,87,88,91,95,146,178,181,185,191,
        267,269,270,291,308,310,311,312,314,317,318,321,324,375,402,405,409,415]
UPPER = [191,80,81,82,13,312,311,310]
LOWER = [95,88,178,87,14,317,402,318]
LEFT_BROW = [276,283,282,295,285,300,293,334,296,336]
LEFT_EYE = [263,249,390,373,374,380,381,382,362,466,388,387,386,385,384,398]
RIGHT_BROW = [46,53,52,65,55,70,63,105,66,107]
RIGHT_EYE = [33,7,163,144,145,153,154,155,133,246,161,160,159,158,157,173]


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''):
            value.update(block)
    return value.hexdigest()


def windows_for(report, frames, width, height):
    """Use the exact exported crop grid, not context frames or another face."""
    windows = []
    previous = 0
    for i, row in enumerate(report.get('windows', [])):
        start, end = round(row['start']*25), round(row['end']*25)
        audit = row['audit']; first, last = audit['output_start_frame'], audit['output_end_frame']
        if not previous <= start < end <= frames or end-start > 450:
            raise ValueError('Unordered, overlapping, out-of-range or unbounded window')
        if end-start != last-first or audit['frames'] != end-start:
            raise ValueError('Export and renderer frame grids differ')
        tracked = audit.get('frame_rois')
        if tracked is not None and len(tracked) < last:
            raise ValueError('Incomplete tracked crop metadata')
        rois = tracked[first:last] if tracked is not None else [audit['roi']]*(end-start)
        for roi in rois:
            if len(roi) != 3 or any(type(v) != int for v in roi):
                raise ValueError('Invalid crop coordinates')
            x, y, size = roi
            if min(x,y) < 0 or size < 50 or x+size > width or y+size > height:
                raise ValueError('Crop outside scene')
        windows.append({'id': i, 'start_frame': start, 'end_frame': end, 'rois': rois})
        previous = end
    if not windows:
        raise ValueError('Benchmark requires renderer crop audits')
    return windows


def observation(value, assessed, total, **extra):
    finite = value is not None and math.isfinite(float(value))
    return {'value': float(value) if finite else None, 'assessed_frames': assessed,
            'eligible_frames': total, 'coverage': assessed/total if total else None,
            'status': 'measured' if finite and assessed else 'unassessed', **extra}


def distribution(values, total):
    valid = [(i,float(v)) for i,v in enumerate(values) if v is not None and math.isfinite(float(v))]
    if not valid:
        return observation(None, 0, total)
    a = np.array([v for _,v in valid]); low = min(valid,key=lambda p:p[1])
    return observation(a.mean(), len(a), total, p05=float(np.percentile(a,5)),
                       minimum=low[1], maximum=float(a.max()), worst_local_frame=low[0])


def retained_silence(speech, fps):
    silence = ~np.asarray(speech,dtype=bool)
    result = np.zeros(len(silence),dtype=bool)
    edges = np.flatnonzero(np.diff(np.r_[False,silence,False]))
    for start,end in edges.reshape(-1,2):
        if end-start >= .3*fps:
            result[start:end] = True
    return result


def landmark_metrics(points, speech, volume, fps=25):
    """THEval formulas with one shared refined mesh; adjacent-only transitions.

    points: N x 478 x 3 normalized coordinates, NaN for missed detections.
    Unlike upstream, missing faces never yield 0.0 and gaps aren't bridged.
    Lip-Sync is an amplitude/openness proxy, not SyncNet or viseme accuracy.
    """
    points = np.asarray(points); n = len(points)
    valid = np.isfinite(points).all(axis=(1,2))
    xy = points[:,:,:2]
    if xy.shape[1] < 468:
        raise ValueError('Expected FaceMesh landmarks')
    p = xy[:,LIPS]*256
    ii,jj = np.triu_indices(len(LIPS),1)
    shape = np.linalg.norm(p[:,ii]-p[:,jj],axis=2)
    lip = float(shape[valid].std(axis=0).mean()) if valid.sum() >= 2 else None
    def center(ids): return xy[:,ids].mean(axis=1)
    le,re = center(LEFT_EYE),center(RIGHT_EYE)
    scale = np.linalg.norm(le-re,axis=1)
    left = np.linalg.norm(center(LEFT_BROW)-le,axis=1)/np.maximum(scale,1e-8)
    right = np.linalg.norm(center(RIGHT_BROW)-re,axis=1)/np.maximum(scale,1e-8)
    adjacent = valid[1:] & valid[:-1] & (scale[1:] > 1e-6) & (scale[:-1] > 1e-6)
    brow = np.r_[np.abs(np.diff(left))[adjacent],np.abs(np.diff(right))[adjacent]]
    # Silent opening follows upstream's euclidean interocular normalization.
    eye_distance = np.linalg.norm(xy[:,33]-xy[:,263],axis=1)
    opening = np.abs(xy[:,UPPER,1]-xy[:,LOWER,1]).mean(axis=1)/np.maximum(eye_distance,1e-8)
    silent = retained_silence(speech,fps)
    silent_valid = silent & valid & (eye_distance > 1e-6)
    a = opening[silent_valid]
    mad = float(np.median(np.abs(a-a.mean()))) if len(a) >= 2 else None
    # Speech/amplitude definition uses horizontal eye distance, as in THEval.
    interocular = np.abs(xy[:,[362,263],0].mean(axis=1)-xy[:,[33,133],0].mean(axis=1))
    openness = np.abs(xy[:,UPPER,1].mean(axis=1)-xy[:,LOWER,1].mean(axis=1))/np.maximum(interocular,1e-8)
    active = np.asarray(speech,dtype=bool) & valid & (interocular > 1e-6)
    o,v = openness[active],np.asarray(volume)[active]
    sync = None
    if np.mean(speech) >= .1 and len(o) >= 2 and np.ptp(o)>1e-8 and np.ptp(v)>1e-8:
        sync = float(np.abs((o-o.min())/(np.ptp(o)+1e-8)-(v-v.min())/(np.ptp(v)+1e-8)).mean())
    return {
        'lip_dynamics': observation(lip,int(valid.sum()),n),
        'eyebrow_dynamics': observation(brow.mean() if len(brow) else None,int(adjacent.sum()),max(0,n-1)),
        'silent_lip_stability': observation(mad,int(silent_valid.sum()),int(silent.sum())),
        'lip_sync': observation(sync,int(active.sum()),int(np.sum(speech))),
    }


def head_metric(poses):
    p = np.asarray(poses,dtype=float); valid = np.isfinite(p).all(axis=1)
    a = p[valid]; adjacent = valid[1:] & valid[:-1]
    value = None
    if len(a) >= 2 and adjacent.any():
        avg_std = a[:,:3].std(axis=0).mean()
        avg_deriv_var = np.diff(p[:,:3],axis=0)[adjacent].var(axis=0).mean()
        avg_trans_var = a[:,3:5].var(axis=0).mean()
        value = np.sqrt(avg_std*avg_deriv_var+avg_trans_var)
    return observation(value,int(valid.sum()),len(p),assessed_transitions=int(adjacent.sum()))


def aggregate(rows):
    result = {}
    for name in NAMES:
        observations = [r['metrics'][name] for r in rows]
        measured = [m for m in observations if m['status']=='measured' and m['value'] is not None]
        weights = [m['assessed_frames'] for m in measured]
        # Ratios distinguish a measured subset from full coverage; no fill-zero.
        result[name] = observation(np.average([m['value'] for m in measured],weights=weights) if sum(weights) else None,
                                  sum(m['assessed_frames'] for m in observations),
                                  sum(m['eligible_frames'] for m in observations),
                                  measured_windows=len(measured), total_windows=len(rows))
        if measured:
            low = min(range(len(rows)),key=lambda i: rows[i]['metrics'][name]['value']
                      if rows[i]['metrics'][name]['status']=='measured' else float('inf'))
            high = max(range(len(rows)),key=lambda i: rows[i]['metrics'][name]['value']
                       if rows[i]['metrics'][name]['status']=='measured' else -float('inf'))
            result[name].update(minimum_window=rows[low]['id'],maximum_window=rows[high]['id'])
    return result
