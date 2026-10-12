"""Local publication checks; no generation or neural inference on the CPU."""
import argparse
import json
from pathlib import Path
import subprocess


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();root=args.output;video=root/'seamus-chris-agents-lightboard.mp4'
    import numpy as np
    import soundfile as sf
    from render import digest
    composition=json.loads((root/'results/seamus-chris-agents-lightboard.composition.json').read_text())
    if digest(video)!=composition['output_sha256']:raise ValueError('Downloaded video checksum changed')
    media=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-show_streams',
        '-show_format','-of','json',str(video)]))
    v=next(s for s in media['streams'] if s['codec_type']=='video')
    a=next(s for s in media['streams'] if s['codec_type']=='audio')
    if v['nb_read_frames']!='750' or v['avg_frame_rate']!='25/1' or float(v['duration'])!=30.:
        raise ValueError('Final video delivery grid changed')
    if a['sample_rate']!='48000' or abs(float(a['duration'])-30)>1/48000:
        raise ValueError('Audio duration or native rate changed')
    subprocess.run(['ffmpeg','-nostdin','-v','error','-xerror','-i',str(video),'-f','null','-'],check=True)
    frames=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0',
        '-show_frames','-show_entries','frame=best_effort_timestamp_time','-of','json',str(video)]))['frames']
    pts=np.array([float(f['best_effort_timestamp_time']) for f in frames])
    if len(pts)!=750 or not np.allclose(pts,np.arange(750)/25,atol=1e-7,rtol=0):
        raise ValueError('Presentation timestamps changed')
    audio=root/'results/local-decoded-audio.wav'
    subprocess.run(['ffmpeg','-nostdin','-v','error','-y','-i',str(video),'-map','0:a:0',
        '-c:a','pcm_f32le',str(audio)],check=True)
    decoded,rate=sf.read(audio,dtype='float32',always_2d=True)
    reference,reference_rate=sf.read(root/'results/aligned/aligned-master.wav',dtype='float32',always_2d=True)
    if rate!=reference_rate or len(decoded)<len(reference) or len(decoded)-len(reference)>1024:
        raise ValueError('Decoded audio coverage changed')
    final=decoded[:len(reference)]
    signal=np.mean(reference.astype(np.float64)**2);error=np.mean((final-reference).astype(np.float64)**2)
    report=dict(policy='longcat-local-media-validation-v1',video_sha256=digest(video),
        width=v['width'],height=v['height'],frames=750,fps=25,video_seconds=30.,
        audio_sample_rate=rate,audio_seconds=float(a['duration']),audio_samples=len(reference),
        decoded_codec_padding_samples=len(decoded)-len(reference),
        full_decode_passed=True,all_presentation_timestamps_checked=True,
        peak_audio_amplitude=float(np.abs(final).max()),clipped_sample_fraction=float((np.abs(final)>=1).mean()),
        aac_snr_against_aligned_pcm_db=float(10*np.log10(signal/max(error,1e-30))),
        scope='Container, timing, decode and codec fidelity; not a human realism score',
        human_review_required=True)
    (root/'results/local-validation.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))


if __name__=='__main__':main()
