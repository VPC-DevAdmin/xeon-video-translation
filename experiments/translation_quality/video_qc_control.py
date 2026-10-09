"""Known audio-offset and frozen-face controls on CUDA, without new inference."""
import json
from pathlib import Path
import subprocess
import torch
import torch.nn.functional as F
from app.decoder import SequentialCudaDecoder
from app.learned_diagnostics import Engine


def main():
    root=Path('/jobs/quality-enhancements-oct9/excerpts');video=root/'003-007-tracked.mp4'
    report=json.loads(video.with_suffix('.quality.json').read_text())
    first,last=report['output_start_frame'],report['output_end_frame']
    audio=root/'control-audio.wav'
    subprocess.run(['ffmpeg','-nostdin','-v','error','-y','-ss',str(first/25),'-i',str(root/'audio-003-007.wav'),
        '-t',str((last-first)/25),'-ar','16000',str(audio)],check=True)
    shifted=root/'control-delayed.wav'
    subprocess.run(['ffmpeg','-nostdin','-v','error','-y','-i',str(audio),'-af','adelay=200:all=1',
        '-t',str((last-first)/25),str(shifted)],check=True)
    decoder=SequentialCudaDecoder(video);crops=[];pos=0
    rois=report['frame_rois'][first:last]
    while pos<len(decoder):
        frames=decoder.read(min(4,len(decoder)-pos))
        crops.extend([F.interpolate(frames[i:i+1,:,y:y+s,x:x+s].float(),(512,512),mode='bilinear',align_corners=False)
            for i,(x,y,s) in enumerate(rois[pos:pos+len(frames)])]);pos+=len(frames)
    crops=torch.cat(crops).byte();engine=Engine();rows={}
    for name,frames,wav in [('aligned',crops,audio),('delayed_5_frames',crops,shifted),('frozen',crops[:1].expand_as(crops),audio)]:
        rows[name]=engine.evaluate(frames,crops,wav,0,len(crops))
        print(name,rows[name]['sync'],flush=True)
    normal,delayed,frozen=(rows[n]['sync'] for n in ('aligned','delayed_5_frames','frozen'))
    passed=bool(normal and delayed and frozen and abs((delayed['offset_frames']-normal['offset_frames'])+5)<=1 and not frozen['reliable'])
    rows['controls_passed']=passed
    (root/'diagnostic-controls.json').write_text(json.dumps(rows,indent=2))
    if not passed:raise RuntimeError('Diagnostic controls failed; do not use these scores for promotion')


if __name__=='__main__':main()
