"""Conservative global audio alignment from complete, consistent diagnostics.

Only move existing samples through verified silent padding. Do not stretch
speech, repair individual words, synthesize new audio or duplicate video frames.
"""
import argparse
import json
from pathlib import Path
import statistics


def choose_offset(qc,timeline):
    expected={t['id'] for t in timeline['turns']};offsets=[]
    if qc['frames']!=750 or qc.get('fps')!=25:return 0,'Incomplete video or wrong frame rate; no timing correction'
    if len(expected)!=4:return 0,'Four complete conversation turns are required'
    for turn in expected:
        rows=[r for r in qc['syncnet'] if r['turn']==turn]
        if len(rows)!=2 or {r['crop_margin'] for r in rows}!={.9,1.}:
            return 0,'Missing crop sensitivity check'
        if any(not r.get('available') or r.get('partial_turn') or r['confidence']<2.5 for r in rows):
            return 0,'Insufficient diagnostic confidence'
        pair=[r['offset_frames'] for r in rows]
        if max(pair)-min(pair)>1:return 0,'Crop margins disagree'
        offsets.extend(pair)
    if max(offsets)-min(offsets)>1:return 0,'Offsets vary across turns; global correction rejected'
    offset=round(statistics.median(offsets))
    if abs(offset)>4:return 0,'Offset exceeds conservative correction bound'
    return offset,'Complete turns agree within one frame at both crop margins'


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--qc',type=Path,required=True);p.add_argument('--timeline',type=Path,required=True)
    p.add_argument('--audio',type=Path,required=True);p.add_argument('--cues',type=Path,required=True)
    p.add_argument('--video',type=Path)
    p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    import torch
    import torch.nn.functional as F
    import soundfile as sf
    from render import digest
    qc=json.loads(args.qc.read_text());timing=json.loads(args.timeline.read_text())
    video=args.video or args.qc.with_name('longcat-720p.mp4')
    if qc['video_sha256']!=digest(video) or qc['timeline_sha256']!=digest(args.timeline):
        raise ValueError('Diagnostics do not describe the supplied video and timeline')
    if timing['master_sha256']!=digest(args.audio):raise ValueError('Dialogue master checksum changed')
    offset,reason=choose_offset(qc,timing);data,rate=sf.read(args.audio,dtype='float32',always_2d=True)
    wave=torch.as_tensor(data,device='cuda');samples=round(offset/25*rate)
    original=wave
    if samples:
        discarded=wave[-samples:] if samples>0 else wave[:-samples]
        if discarded.abs().max()>1e-6:raise ValueError('Timing correction would remove audible samples')
        wave=(F.pad(wave.T,(samples,0))[:,:len(wave)] if samples>0
              else F.pad(wave[-samples:].T,(0,-samples))).T
    if wave.shape!=original.shape:raise RuntimeError('Timing correction changed the delivery clock')
    args.output.mkdir(exist_ok=True,parents=True)
    sf.write(args.output/'aligned-master.wav',wave.cpu().numpy(),rate,subtype='PCM_24')
    for turn in timing['turns']:
        for key in ('start','end'):turn[key]=round(turn[key]+offset/25,6)
    for word in timing['words']:
        for key in ('start','end'):word[key]=round(word[key]+offset/25,6)
    cues=json.loads(args.cues.read_text())
    for cue in cues:
        for key in ('first','last','anchor_seconds'):cue[key]=round(cue[key]+offset/25,6)
    timing['publication_audio_offset_seconds']=offset/25
    timing['channels_refer_to_original_conditioning']=True
    timing['master_sha256']=digest(args.output/'aligned-master.wav')
    (args.output/'audio-timeline.json').write_text(json.dumps(timing,indent=2))
    (args.output/'cues.json').write_text(json.dumps(cues,indent=2))
    report=dict(policy='complete-turns-silent-padding-alignment-v1',offset_frames=offset,
        audio_offset_seconds=offset/25,applied=bool(samples),reason=reason,
        input_audio_sha256=digest(args.audio),output_audio_sha256=digest(args.output/'aligned-master.wav'),
        diagnostic_sha256=digest(args.qc),sample_rate=rate,samples=len(wave),
        input_video_sha256=qc['video_sha256'],
        audio_stretch=False,removed_padding_is_silent=True,video_frame_changes=False,
        confidence_threshold_calibrated=False,human_review_required=True)
    (args.output/'alignment.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))


if __name__=='__main__':main()
