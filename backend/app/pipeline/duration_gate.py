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


def extend_ends(root, path, segments, *, offset=0., total=None, reach=.8):
    """Move each line's end to where its speech is measured to stop.

    The recogniser's word times often clip the tail of a sentence's last word, so a
    line's `end` can fall a few tenths of a second before the speaker stops. Speech
    fitted to that slot finishes early and leaves the original mouth moving in a
    silence. Each line is measured from its start to the next line's start; when
    speech is still running at the recorded end, the end moves to the close of that
    run, by at most `reach` seconds. A run that carries on into the next line is
    left alone, since no boundary can be measured there. The recorded value is kept
    as `asr_end`. Returns the number of lines moved.
    """
    moved=0
    for i,segment in enumerate(segments):
        start,end=float(segment['start']),float(segment['end'])
        limit=float(segments[i+1]['start']) if i+1<len(segments) else (float(total) if total is not None else end)
        if 'asr_end' in segment or limit-end<.08 or end<=start:continue
        rows=activity(root,path,offset+start,offset+limit)['intervals']
        at=end-start
        run=next((r for r in rows if r['start']<=at+.12 and r['end']>at),None)
        if run is None or run['end']>=limit-start-.02:continue
        new=round(min(start+run['end'],end+reach,limit),3)
        if new-end<.04:continue
        segment['asr_end']=end; segment['end']=new; moved+=1
    return moved


def metrics(activity):
    rows=activity['intervals']
    pauses=[b['start']-a['end'] for a,b in zip(rows,rows[1:])]
    return {'first':rows[0]['start'] if rows else 0., 'last':rows[-1]['end'] if rows else 0.,
        'active_seconds':sum(r['end']-r['start'] for r in rows),
        'span_seconds':rows[-1]['end']-rows[0]['start'] if rows else 0.,
        'pause_seconds':sum(pauses),'longest_pause_seconds':max(pauses,default=0.)}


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


# Short sentence openers a speaker of the language uses in ordinary fluent speech. One may be
# put in front of a line that still ends early after slow_to_fill. They are words, not
# hesitation sounds: "um" is unreliable to synthesise and recognisers drop it, so a take with
# one would not match its script. A language with no entry skips the step.
CONNECTIVES = {
    'hu': ('Nos,', 'Tehát,'), 'en': ('So,', 'Well,'), 'es': ('Bueno,', 'Pues,'), 'fr': ('Alors,', 'Eh bien,'),
    'de': ('Also,', 'Nun,'), 'it': ('Allora,', 'Ecco,'), 'pt': ('Bem,', 'Então,'), 'nl': ('Nou,', 'Dus,'),
    'pl': ('Otóż,', 'No więc,'),
}


def with_connective(text, language, choice=0):
    """`text` led by the language's `choice`-th opener, or None when there is none to add."""
    words=CONNECTIVES.get((language or '').split('-')[0].lower(),())
    body=text.lstrip()
    if choice>=len(words) or not body or any(body.lower().startswith(w.rstrip(',').lower()) for w in words):return None
    # A sentence that opens with a name or an acronym keeps its capital.
    first=body.split()[0]
    keep=any(c.isdigit() for c in first) or sum(c.isupper() for c in first)>1
    return f"{words[choice]} {body if keep else body[0].lower()+body[1:]}"


def slow_to_fill(path, source_activity, measure, report, limit):
    """Slow a take that ends early, evenly, so its speech ends where the source's does.

    The whole take is slowed by one factor at constant pitch (ffmpeg atempo), so every
    word is a little slower and none is drawn out; `limit` bounds the factor (0.07 = 7%
    slower at most). Nothing changes unless the take ends earlier than the tolerance
    allows, and the slowed take is kept only if it scores better. Returns the
    assessment to use and the factor applied (1.0 when unchanged).
    """
    import subprocess
    early=-report['finish_error_seconds']
    spoken=report['target']['last']
    if limit<=0 or early<=report['tolerance_seconds'] or spoken<=0:return report,1.
    # Aim just inside the source's end so rounding cannot push the line late.
    factor=min(1+limit,(report['source']['last']-.04)/spoken)
    if factor<1.005:return report,1.
    path=Path(path); slowed=path.with_name(path.stem+'.slow-fill.wav')
    try:
        subprocess.run(['ffmpeg','-nostdin','-v','error','-y','-i',str(path),'-filter:a',f'atempo={1/factor:.5f}',
            '-c:a','pcm_s16le',str(slowed)],check=True,capture_output=True)
        current=assess(source_activity,measure(slowed))
        if current['penalty']<report['penalty'] or (current['passed'] and not report['passed']):
            shutil.copyfile(slowed,path)
            return current,round(factor,4)
        return report,1.
    except (subprocess.CalledProcessError,OSError):
        # A take ffmpeg cannot read or slow is left as it was; the line keeps its timing flag.
        return report,1.
    finally:
        slowed.unlink(missing_ok=True)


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
