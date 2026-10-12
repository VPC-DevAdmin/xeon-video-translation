"""Publish completed checkpoint pixels for review without rerunning diffusion."""
import argparse
from pathlib import Path
import subprocess


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results',type=Path,required=True)
    p.add_argument('--segments',type=int,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    import torch
    from encoder import GpuEncoder
    cache=args.results/'checkpoints-720p';encoder=None;count=0
    silent=args.output.with_name(args.output.stem+'.silent.mp4')
    try:
        for i in range(args.segments):
            rgb=torch.load(cache/f'frames-{i:02d}.pt',map_location='cuda',weights_only=True)
            if encoder is None:encoder=GpuEncoder(silent,rgb.shape[-1],rgb.shape[-2])
            encoder.write(rgb);count+=len(rgb);del rgb
        encoder.finish(count)
    except BaseException:
        if encoder is not None:encoder.abort()
        raise
    subprocess.run(['ffmpeg','-v','error','-y','-i',str(silent),'-i',str(args.results/'conversation-master.wav'),
        '-t',str(count/25),'-map','0:v:0','-map','1:a:0','-c:v','copy','-c:a','aac','-b:a','320k',str(args.output)],check=True)
    print(f'Published {count} existing generated frames ({count/25:.2f} seconds)')


if __name__=='__main__':main()
