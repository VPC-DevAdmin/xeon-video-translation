"""CUDA lightboard overlay on generated pixels with approved native-rate audio."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--video',type=Path,required=True);p.add_argument('--audio',type=Path,required=True)
    p.add_argument('--graphics',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--cues',type=Path)
    args=p.parse_args();sys.path.insert(0,str(Path(__file__).parent))
    from lightboard import opacity
    from encoder import GpuEncoder
    from decoder import SequentialCudaDecoder
    import torch
    import torch.nn.functional as F
    import numpy as np
    from PIL import Image
    info=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0',
        '-show_streams','-of','json',str(args.video)]))['streams'][0]
    if int(info['nb_read_frames'])!=750 or info['avg_frame_rate']!='25/1':raise ValueError('Require exactly 30 seconds at 25 fps')
    height,width=info['height'],info['width']
    cues_path=args.cues or args.graphics/'cues.json'
    entries=json.loads(cues_path.read_text());sprites=[]
    for entry in entries:
        pixels=np.array(Image.open(args.graphics/(entry['id']+'.png')).convert('RGBA'))
        sprite=torch.as_tensor(pixels,device='cuda').permute(2,0,1).float()/255
        sprite=F.interpolate(sprite[None],size=(height,width),mode='bilinear',align_corners=False)[0]
        sprites.append((entry,sprite))
    silent=args.output.with_name(args.output.stem+'.silent.mp4');encoder=GpuEncoder(silent,width,height);count=0
    decoder=SequentialCudaDecoder(args.video)
    try:
        while count < 750:
            for frame in decoder.read(min(4,750-count)):
                rgb=frame.float()
                for entry,sprite in sprites:
                    a=opacity(count/25,entry['first'],entry['last'])
                    if a:
                        alpha=sprite[3:]*a
                        rgb=rgb*(1-alpha)+sprite[:3]*255*alpha
                encoder.write(rgb.round().clamp(0,255).byte()[None]);count+=1
        encoder.finish(750)
    except BaseException:
        encoder.abort();raise
    subprocess.run(['ffmpeg','-nostdin','-v','error','-y','-i',str(silent),'-i',str(args.audio),
        '-map','0:v:0','-map','1:a:0','-c:v','copy','-c:a','aac','-b:a','320k',
        '-ar','48000','-movflags','+faststart',str(args.output)],check=True)
    report=dict(policy='cuda-lightboard-composite-v1',frames=count,fps=25,seconds=count/25,
        input_sha256=hashlib.sha256(args.video.read_bytes()).hexdigest(),
        audio_master_sha256=hashlib.sha256(args.audio.read_bytes()).hexdigest(),
        output_sha256=hashlib.sha256(args.output.read_bytes()).hexdigest(),
        learned_face_rerender=False,device='cuda',decoder='NVDEC',encoder='NVENC P7 CQ16',
        cue_times=entries,decoder_audit=decoder.audit(),audio_time_stretch=False,human_review_pending=True)
    args.output.with_suffix('.composition.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))


if __name__=='__main__':main()
