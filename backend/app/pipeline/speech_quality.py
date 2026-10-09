"""Conservative source-relative speech screening; estimates are not human ratings.

Whole utterances only. A gate can request another complete take, never splice
words or change a script. Spanish MOS remains advisory (English-trained model).
"""
import hashlib
import json
import math
from pathlib import Path
import urllib.request

from ..config import settings
from . import duration_gate
from .speech_candidates import sha256

POLICY = 'source-relative-speech-quality-v1'
ENGINE_POLICY = 'cuda-speech-quality-v1'
MOS_SHA = 'b18b3ac60227267cfb91e5d00ce22cc7b73716fd92f269484da1446e27031a40'
PITCH_SHA = 'b9aeaeb673436eeda50ceafd632aa681aa63417e52eae4207503d180c9b10015'
DEVICES = {name:'cuda' for name in ('mos','pitch','spectrogram','resampler','waveform_diagnostics')}


def valid(result, checksum, start, end):
    if not isinstance(result, dict): return False
    if (result.get('policy') != ENGINE_POLICY or result.get('mos_model_sha256') != MOS_SHA
        or result.get('pitch_model_sha256') != PITCH_SHA or result.get('audio_sha256') != checksum
        or result.get('cpu_offload') is not False or result.get('devices') != DEVICES
        or result.get('start_seconds') != start or result.get('mos_is_human_rating') is not False
        or result.get('mos_supported_language') != 'en'): return False
    def finite(value): return type(value) in (int,float) and math.isfinite(value)
    stopped = result.get('end_seconds')
    if not finite(stopped) or stopped <= start: return False
    if end is not None and not -.0001 <= end-stopped <= settings.tts_timing_tolerance: return False
    seconds = result.get('seconds')
    if not finite(seconds) or not 0 < seconds <= 45 or abs(seconds-(stopped-start)) > .001: return False
    mos = result.get('estimated_mos')
    if not finite(mos) or not 0 <= mos <= 6: return False
    for name in ('clipping_fraction','click_fraction'):
        value = result.get(name)
        if not finite(value) or not 0 <= value <= 1: return False
    pitch, repeat = result.get('pitch'),result.get('repetition')
    if not isinstance(pitch,dict) or not isinstance(repeat,dict): return False
    for name in ('p10_hz','median_hz','p90_hz','flat_pitch_seconds','voiced_seconds'):
        if not finite(pitch.get(name)) or pitch[name] < 0: return False
    if not 0 <= pitch['p10_hz'] <= pitch['median_hz'] <= pitch['p90_hz'] <= 650: return False
    if pitch['flat_pitch_seconds'] > pitch['voiced_seconds']+.011 or pitch['voiced_seconds'] > seconds+.03: return False
    return (finite(repeat.get('repeat_fraction')) and 0 <= repeat['repeat_fraction'] <= 1
        and finite(repeat.get('repeat_lag_seconds')) and 0 <= repeat['repeat_lag_seconds'] <= .36)


def measure(root, path, start=0., end=None):
    checksum = sha256(path)
    key = hashlib.sha256(json.dumps([ENGINE_POLICY,MOS_SHA,PITCH_SHA,checksum,start,end]).encode()).hexdigest()
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    record=root/(key+'.json')
    try: result=json.loads(record.read_text())
    except (OSError,ValueError): result=None
    if not valid(result,checksum,start,end):
        request=urllib.request.Request(settings.tts_speech_qc_url.rstrip('/')+'/quality',
            data=json.dumps({'audio_path':str(path),'start_seconds':start,'end_seconds':end}).encode(),
            headers={'Content-Type':'application/json'})
        with urllib.request.urlopen(request,timeout=settings.tts_speech_qc_timeout_seconds) as response:
            result=json.load(response)
        if not valid(result,checksum,start,end): raise RuntimeError('Speech quality returned incompatible GPU evidence')
        record.write_text(json.dumps(result,ensure_ascii=False,indent=2))
    return result


def assess(source, target, source_activity, target_activity, language):
    s,t=source['pitch'],target['pitch']
    enough_voicing=min(s['voiced_seconds'],t['voiced_seconds']) >= .3
    shift=12*math.log2(t['median_hz']/s['median_hz']) if enough_voicing and min(s['median_hz'],t['median_hz'])>0 else 0.
    extra_hold=t['flat_pitch_seconds']-s['flat_pitch_seconds']
    sm,tm=duration_gate.metrics(source_activity),duration_gate.metrics(target_activity)
    extra_pause=max(0.,tm['pause_seconds']-sm['pause_seconds'])
    # Three conditions together protect normal rising questions, emphasis and
    # sustained source vowels. These are conservative risk proxies, not a
    # learned singing/stuttering classifier.
    flags=[]
    if enough_voicing and t['flat_pitch_seconds'] >= .349 and extra_hold >= .199 and shift >= 3.:
        flags.append('unexpected_sustained_pitch')
    if (target['seconds'] <= 8 and extra_pause > .35
        and tm['longest_pause_seconds'] > max(.45,sm['longest_pause_seconds']+.25)):
        flags.append('unexpected_phrase_interruption')
    if target['repetition']['repeat_fraction'] > max(.06,source['repetition']['repeat_fraction']+.04):
        flags.append('repeated_waveform_blocks')
    if target['clipping_fraction'] > max(.003,source['clipping_fraction']+.002): flags.append('clipping')
    if target['click_fraction'] > max(.0005,source['click_fraction']+.0003): flags.append('clicks')
    return {'policy':POLICY,'passed':not flags,'retry_recommended':bool(flags),
        'review_required':not enough_voicing,'reasons':flags,
        'pitch_shift_semitones':round(shift,3),'extra_flat_pitch_seconds':round(extra_hold,3),
        'added_pause_seconds':round(extra_pause,3),'pitch_confidence_sufficient':enough_voicing,
        'estimated_mos':target['estimated_mos'],'mos_advisory_only':True,
        'mos_language_supported':language=='en','perceptual_quality_certified':False}
