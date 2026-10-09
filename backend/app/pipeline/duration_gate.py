"""Measure spoken activity, then retry translations against source timing.

Silence padding cannot satisfy this gate. Activity intervals never edit audio.
"""
import hashlib
import json
import math
from pathlib import Path
import shutil
import urllib.request
from ..config import settings

POLICY = 'spoken-duration-gate-v1'
ACTIVITY_POLICY = 'silero-cuda-activity-v1'
VAD_REVISION = '5cd7945676eb32225748052e2e6a0580e4686a08'
VAD_SHA256 = 'e1122837f4154c511485fe0b9c64455f7b929c96fbb8d79fbdb336383ebd3720'


def activity(root, path, start=0., end=None):
    from .speech_candidates import sha256
    checksum = sha256(path)
    key = hashlib.sha256(json.dumps([ACTIVITY_POLICY,VAD_SHA256,checksum,start,end]).encode()).hexdigest()
    root = Path(root); root.mkdir(parents=True,exist_ok=True)
    record = root / (key+'.json')
    try:
        result = json.loads(record.read_text())
    except (OSError,ValueError):
        result = None
    def valid(result):
        if not isinstance(result,dict):return False
        if (result.get('policy') != ACTIVITY_POLICY or result.get('revision') != VAD_REVISION
            or result.get('model_sha256') != VAD_SHA256 or result.get('audio_sha256') != checksum
            # The final ASR segment can end a few samples beyond the audio
            # file; allow only the existing bounded timeline tolerance.
            or result.get('start_seconds') != start or (end is not None and not
                -.0001 <= end-result.get('end_seconds',-1) <= settings.tts_timing_tolerance)
            or result.get('devices') != {'vad':'cuda','resampler':'cuda'} or result.get('cpu_offload') is not False):
            return False
        seconds=result.get('seconds',0)
        if not isinstance(seconds,(int,float)) or not math.isfinite(seconds) or seconds<=0:return False
        previous=0
        for row in result.get('intervals',[]):
            a,b=row.get('start',-1),row.get('end',-1)
            if not all(isinstance(v,(int,float)) and math.isfinite(v) for v in [a,b]) or not previous<=a<b<=seconds+.001:return False
            previous=b
        return isinstance(result.get('intervals'),list)
    if not valid(result):
        request = urllib.request.Request(settings.tts_speech_qc_url.rstrip('/')+'/activity',
            data=json.dumps({'audio_path':str(path),'start_seconds':start,'end_seconds':end}).encode(),
            headers={'Content-Type':'application/json'})
        with urllib.request.urlopen(request,timeout=settings.tts_speech_qc_timeout_seconds) as response:
            result=json.load(response)
        if not valid(result):raise RuntimeError('Speech activity returned incompatible GPU evidence')
        record.write_text(json.dumps(result,ensure_ascii=False,indent=2))
    return result


def metrics(activity):
    rows=activity['intervals']
    pauses=[b['start']-a['end'] for a,b in zip(rows,rows[1:])]
    return {'first':rows[0]['start'] if rows else 0., 'last':rows[-1]['end'] if rows else 0.,
        'active_seconds':sum(r['end']-r['start'] for r in rows),
        'span_seconds':rows[-1]['end']-rows[0]['start'] if rows else 0.,
        'pause_seconds':sum(pauses),'longest_pause_seconds':max(pauses,default=0.)}


def windowed_activity(root,path,seconds):
    """Bound GPU VAD requests for long render spans; preserve global onsets."""
    if not math.isfinite(seconds) or seconds<=0:raise ValueError('Invalid activity duration')
    intervals=[];offset=0.
    while offset<seconds:
        stop=min(seconds,offset+30.)
        left=max(0.,offset-.5);right=min(seconds,stop+.5)
        measured=activity(root,path,left,right)
        for row in measured['intervals']:
            a=max(offset,left+row['start']);b=min(stop,left+row['end'])
            if b>a:intervals.append({'start':a,'end':b})
        offset=stop
    merged=[]
    for row in intervals:
        if merged and row['start']-merged[-1]['end']<=.04:
            merged[-1]['end']=max(merged[-1]['end'],row['end'])
        else:merged.append(row)
    return {'policy':'bounded-cuda-activity-plan-v1','seconds':seconds,'intervals':merged,
            'source_activity_policy':ACTIVITY_POLICY,'context_seconds':.5}


def assess(source, target, *, onset_shift=0., time_factor=1.):
    if not math.isfinite(time_factor) or time_factor<=0:raise ValueError('Invalid timing factor')
    s,t=metrics(source),metrics(target)
    t={key:value/time_factor for key,value in t.items()}
    if s['active_seconds']<=0:raise ValueError('No source speech detected; review source timestamps/audio')
    start_error=t['first']+onset_shift-s['first']
    finish_error=t['last']+onset_shift-s['last']
    extra_pause=max(0,t['pause_seconds']-s['pause_seconds'])
    longest_limit=max(.8,s['longest_pause_seconds']+settings.tts_pause_tolerance_seconds)
    tolerance=settings.tts_spoken_finish_tolerance_seconds
    violations={
        'speech_missing':1. if t['active_seconds']<=0 else 0.,
        'onset':max(0,abs(start_error)-tolerance-settings.tts_timing_tolerance),
        'finish':max(0,abs(finish_error)-tolerance),
        'added_pauses':max(0,extra_pause-settings.tts_pause_tolerance_seconds),
        'long_pause':max(0,t['longest_pause_seconds']-longest_limit),
    }
    return {'policy':POLICY,'passed':not any(v>1e-5 for v in violations.values()),
        'penalty':round(sum(violations.values()),4),'violations':violations,
        'source':s,'target':t,'finish_error_seconds':round(finish_error,4),
        'added_pause_seconds':round(extra_pause,4),
        'tolerance_seconds':tolerance,'pause_tolerance_seconds':settings.tts_pause_tolerance_seconds,
        'longest_pause_limit_seconds':round(longest_limit,4),'measurement_is_perceptual':False}


def fit(path, text, source_text, language, source_activity, measure, generate, *, glossary=None):
    """Keep the closest content-verified take; bounded retry evidence survives.

    generate must enforce complete speech and voice checks. Failed candidates
    never replace the retained take. Final placement/compression is checked later.
    """
    from .quality import rewrite_for_duration
    from .tts import TTSError
    report=assess(source_activity,measure(path))
    attempts=[]
    feedback_text,feedback= text,report
    for attempt in range(settings.tts_spoken_timing_retries):
        if report['passed']:break
        candidate=Path(path).with_name(f'{Path(path).stem}.spoken-fit-{attempt}.wav')
        value=text
        try:
            if attempt:
                target=feedback['source']['active_seconds']
                measured=feedback['target']['active_seconds']
                value=rewrite_for_duration(feedback_text,source_text,language,target,measured,glossary,
                    timing_feedback=feedback)
            seconds=generate(value,candidate)
            if seconds is None or not math.isfinite(seconds) or seconds<=0:
                raise ValueError('Candidate speech did not pass content verification')
            current=assess(source_activity,measure(candidate))
            feedback_text,feedback=value,current
            accepted=current['penalty']<report['penalty'] or (current['passed'] and not report['passed'])
            attempts.append({'attempt':attempt+1,'kind':'natural_delivery' if attempt==0 else 'timed_translation',
                'text':value,'seconds':seconds,'assessment':current,'accepted':accepted})
            if accepted:
                shutil.copyfile(candidate,path)
                text,report=value,current
        except (ValueError, TTSError) as exc:
            attempts.append({'attempt':attempt+1,'accepted':False,'reason':str(exc)})
        finally:
            candidate.unlink(missing_ok=True)
    return text,report,attempts
