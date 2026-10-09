"""Encode visible CUDA negative controls to check exported-video diagnostics.

These synthetic defects test detection coverage; they are never repair outputs.
Run with the TBDub GPU image and /gpu plus /opt/TBDub on PYTHONPATH.
"""
import argparse
from pathlib import Path

def main():
    import torch
    import torch.nn.functional as F
    from app.decoder import SequentialCudaDecoder
    from app.encoder import GpuEncoder
    from app.engine import probe
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True)
    p.add_argument('--root',type=Path,required=True);p.add_argument('--roi',type=int,nargs=3,required=True)
    a=p.parse_args();a.root.mkdir(parents=True,exist_ok=True)
    video=next(s for s in probe(a.input)['streams'] if s['codec_type']=='video')
    x,y,size=a.roi
    for kind in ['background-tint','face-hold','chin-blur']:
        decoder=SequentialCudaDecoder(a.input);frames=len(decoder)
        writer=GpuEncoder(a.root/(kind+'.mp4'),video['width'],video['height']);index=0;held=None
        try:
            while index<frames:
                n=min(4,frames-index);scene=decoder.read(n).clone()
                for j in range(n):
                    patch=scene[j:j+1,:,y:y+size,x:x+size]
                    if index+j==60:held=patch.clone()
                    if 61<=index+j<=66:
                        if kind=='background-tint':patch[:,0]=(patch[:,0].short()+16).clamp(0,255).byte()
                        elif kind=='face-hold':patch.copy_(held)
                        else:
                            lo,hi=round(size*.45),round(size*.70)
                            region=patch[:,:,lo:hi]
                            region.copy_(F.avg_pool2d(region.float(),15,stride=1,padding=7).round().byte())
                writer.write(scene);index+=n
            writer.finish(frames)
        finally:writer.abort()
        print(kind,'encoded',frames,flush=True)

if __name__=='__main__':main()
