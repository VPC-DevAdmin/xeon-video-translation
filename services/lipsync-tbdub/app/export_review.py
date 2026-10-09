"""Bounded CUDA review of decoded scene pixels, including exported boundaries.

Signals are source-relative review cues with uncalibrated thresholds. They do
not rate lip anatomy or certify perceptual quality.
"""
from collections import deque
import hashlib
from pathlib import Path
import time

POLICY = 'cuda-export-video-qc-v1'


def digest(path):
    value=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b''):value.update(block)
    return value.hexdigest()


def validate_windows(windows, frames, width, height):
    previous_end=0
    for window in windows:
        start,end=window['start_frame'],window['end_frame']
        if not (type(start)==type(end)==int and previous_end<=start<end<=frames and end-start<=450):
            raise ValueError('Review windows must be ordered, disjoint and bounded to 18 seconds')
        rois=window.get('frame_rois') or [window['roi']]*(end-start)
        if len(rois)!=end-start:raise ValueError('Missing exported crop coordinates')
        for roi in rois:
            if len(roi)!=3 or any(type(v)!=int for v in roi):raise ValueError('Invalid crop coordinates')
            x,y,size=roi
            if min(x,y)<0 or size<50 or x+size>width or y+size>height:raise ValueError('Review crop outside scene')
        previous_end=end


def background_audit(generated, reference, labels, first, last):
    import torch
    import torch.nn.functional as F
    from .foreground import HEAD_CLASSES
    from .pooling import dilate
    head=torch.isin(labels,labels.new_tensor(HEAD_CLASSES))[:,None]
    # Leave a generous silhouette margin. Compare only distant background.
    distant=~(dilate(head.float(),65)>0)
    difference=generated.float()-reference.float()
    samples=distant.sum((2,3)).clamp_min(1)
    bias=(difference*distant).sum((2,3))/samples
    coverage=distant.float().mean((1,2,3))
    flagged=(bias.abs().amax(1)>2)&(coverage>.02)
    return {'kind':'distant-background channel bias; not a ghosting classifier',
        'maximum_channel_bias':float(bias[first:last].abs().max()),
        'minimum_background_coverage':float(coverage[first:last].min()),
        'review_frames':(torch.nonzero(flagged[first:last]).flatten()+first).cpu().tolist(),
        'threshold_calibrated':False}


def review(req, face_parser):
    import torch
    import torch.nn.functional as F
    from .decoder import SequentialCudaDecoder
    from .engine import probe
    from .diagnostics import temporal_audit,appearance_audit,appearance_transition_audit
    from .learned_diagnostics import evaluate
    began=time.perf_counter()
    source=SequentialCudaDecoder(req.source_path);final=SequentialCudaDecoder(req.video_path)
    frames=len(final)
    info=next(s for s in probe(req.video_path)['streams'] if s['codec_type']=='video')
    from fractions import Fraction
    if Fraction(info['avg_frame_rate'])!=25:raise ValueError('Export review requires the 25 FPS grid')
    source_info=next(s for s in probe(req.source_path)['streams'] if s['codec_type']=='video')
    if (source_info['width'],source_info['height'])!=(info['width'],info['height']):
        raise ValueError('Source and final scene dimensions differ')
    if Fraction(source_info['avg_frame_rate'])!=25 or len(source)<req.source_first_frame+frames:
        raise ValueError('Source does not cover the exported timeline')
    windows=[w.model_dump() if hasattr(w,'model_dump') else w for w in req.windows]
    validate_windows(windows,frames,info['width'],info['height'])
    handoffs=[w.model_dump() if hasattr(w,'model_dump') else w for w in getattr(req,'handoffs',[])]
    # Tail review intervals may overlap active speech windows. They share the
    # same full-scene decoder pass; retain only small face crops for their short
    # intervals, then release them immediately after assessment.
    for window in handoffs:
        validate_windows([window],frames,info['width'],info['height'])
        if window['end_frame']-window['start_frame']>42:
            raise ValueError('Handoff review exceeds the bounded settling interval')
    handoffs.sort(key=lambda w:w['start_frame'])
    handoff_reports=[];active=[];next_handoff=0
    def collect_handoffs(index,a,b):
        nonlocal next_handoff
        while next_handoff<len(handoffs) and handoffs[next_handoff]['start_frame']==index:
            active.append((handoffs[next_handoff],[],[]));next_handoff+=1
        if len(active)>16:raise ValueError('Too many simultaneous outgoing faces')
        for window,refs,outs in active:
            x,y,size=window['roi']
            def resize(v):
                return F.interpolate(v[:,:,y:y+size,x:x+size].float(),(512,512),mode='bilinear',align_corners=False,antialias=True).round().byte()
            refs.append(resize(a));outs.append(resize(b))
        completed=[item for item in active if item[0]['end_frame']==index+1]
        for window,refs,outs in completed:
            r,g=torch.cat(refs),torch.cat(outs);labels,_=face_parser.parse(r)
            diagnostic=appearance_transition_audit(g,r,labels)
            temporal=temporal_audit(g,r,0,len(g))
            # Shot cuts reset appearance expectations; do not flag them as pops.
            for report in (diagnostic,temporal):
                report['review_frames']=[i for i in report['review_frames'] if window['start_frame']+i not in req.cut_frames]
            handoff_reports.append({**window,'appearance_transition':diagnostic,'temporal_diagnostics':temporal})
        active[:]=[item for item in active if item[0]['end_frame']!=index+1]
    # Only 32 full scene frames remain resident between windows. Face crops
    # are bounded to one 18-second core plus context, independent of clip length.
    recent=deque(maxlen=32);position=0
    skipped=0
    while skipped<req.source_first_frame:
        n=min(4,req.source_first_frame-skipped);source.read(n);skipped+=n
    def read_to(end, consume=None):
        nonlocal position
        while position<end:
            n=min(4,end-position);a=source.read(n);b=final.read(n)
            for j in range(n):
                item=(position+j,a[j:j+1],b[j:j+1]);recent.append(item)
                collect_handoffs(*item)
                if consume:consume(*item)
            position+=n
    cuts=set(req.cut_frames)
    reports=[]
    for window in windows:
        start,end=window['start_frame'],window['end_frame']
        left_cut=max((c for c in cuts if c<=start),default=0)
        right_cut=min((c for c in cuts if c>=end),default=frames)
        lo=max(left_cut,start-15);hi=min(right_cut,frames,end+15)
        if lo<max(0,position-32):raise ValueError('Export context buffer was exceeded')
        read_to(lo)
        rois=window.get('frame_rois') or [window['roi']]*(end-start)
        references=[];outputs=[]
        def crop(index,a,b):
            if not lo<=index<hi:return
            x,y,size=rois[min(end-start-1,max(0,index-start))]
            def resize(value):
                return F.interpolate(value[:,:,y:y+size,x:x+size].float(),(512,512),mode='bilinear',
                    align_corners=False,antialias=True).round().clamp(0,255).byte()
            references.append(resize(a));outputs.append(resize(b))
        for item in recent:
            if lo<=item[0]<min(hi,position):crop(*item)
        read_to(hi,crop)
        r,g=torch.cat(references),torch.cat(outputs)
        if len(g)!=hi-lo:raise RuntimeError('Decoded review skipped a frame')
        first,last=start-lo,end-lo
        labels,_=face_parser.parse(r)
        temporal=temporal_audit(g,r,first,last)
        appearance=appearance_audit(g,r,first,last,source_labels=labels)
        background=background_audit(g,r,labels,first,last)
        learned=evaluate(g,r,req.audio_path,first,last,
            audio_start_frame=req.audio_offset_frames+lo,audio_frames=hi-lo)
        reports.append({'start_frame':start,'end_frame':end,'frames':end-start,
            'context_start_frame':lo,'temporal_diagnostics':temporal,
            'appearance_diagnostics':appearance,'background_diagnostics':background,
            'learned_diagnostics':learned})
        del r,g,references,outputs,labels
    read_to(frames)
    if active or next_handoff!=len(handoffs):raise RuntimeError("Handoff review skipped a frame range")
    cues=set()
    for row in handoff_reports:
        cues.update(row["start_frame"]+i for i in row["appearance_transition"]["review_frames"]+row["temporal_diagnostics"]["review_frames"])
    for row in reports:
        lo=row['context_start_frame']
        for frame in row['temporal_diagnostics']['review_frames']+row['background_diagnostics']['review_frames']:
            cues.add(lo+frame)
        for key in ('chin_texture_review_frames','upper_face_review_frames'):
            cues.update(lo+i for i in row['appearance_diagnostics'][key])
    return {'policy':POLICY,'scope':'decoded_full_scene','device':'cuda','cpu_offload':False,
        'video_sha256':digest(req.video_path),'source_sha256':digest(req.source_path),
        'audio_sha256':digest(req.audio_path),'frames':frames,'windows':reports,'handoffs':handoff_reports,
        'review_seconds':[round(i/25,3) for i in sorted(cues)],'review_required':True,
        'perceptual_quality_certified':False,'thresholds_calibrated':False,
        'decoder_audit':{'source':source.audit(),'final':final.audit()},
        'seconds':time.perf_counter()-began}
