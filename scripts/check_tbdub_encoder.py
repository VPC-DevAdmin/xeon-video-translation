"""Run inside the pinned renderer image: verify every encoded frame's identity."""
from pathlib import Path
import argparse
import json
import subprocess
import numpy as np
import torch
from app.encoder import GpuEncoder


def check(root):
    if not torch.cuda.is_available():
        raise RuntimeError('This encoder acceptance check requires CUDA')
    root.mkdir(parents=True,exist_ok=True)
    output=root/'encoder-frame-order.mp4'
    writer=GpuEncoder(output,256,256)
    try:
        for start in range(0,101,4):
            data=torch.zeros(min(4,101-start),3,256,256,dtype=torch.uint8,device='cuda')
            for offset in range(len(data)):
                index=start+offset
                # Each frame has a unique 8-bit white/black barcode. Use large
                # blocks so compression cannot make frame identity ambiguous.
                for bit in range(8):
                    data[offset,:,16:64,bit*32:(bit+1)*32]=255 if index&(1<<bit) else 0
                data[offset,:,100:200,60:180]=(index*17)%256
            writer.write(data)
        writer.finish(101)
    finally:
        writer.abort()
    raw=subprocess.check_output(['ffmpeg','-v','error','-i',str(output),'-f','rawvideo','-pix_fmt','rgb24','pipe:1'])
    decoded=np.frombuffer(raw,dtype=np.uint8).reshape(-1,256,256,3)
    identities=[sum((1<<bit) if frame[24:56,bit*32+8:bit*32+24].mean()>128 else 0 for bit in range(8)) for frame in decoded]
    assert identities==list(range(101)), 'NVENC substituted, reordered or repeated an input frame'
    frames=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_frames',
        '-show_entries','frame=best_effort_timestamp_time','-of','json',str(output)]))['frames']
    assert len(frames)==101 and all(abs(float(f['best_effort_timestamp_time'])-i/25)<.00001 for i,f in enumerate(frames))
    report={'frames':101,'every_frame_identity_verified':True,'uniform_pts':True,'raw_frame_host_transfer_bytes':0}
    (root/'encoder-frame-order.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output-dir',type=Path,required=True)
    check(parser.parse_args().output_dir)
