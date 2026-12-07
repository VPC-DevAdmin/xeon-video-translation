"""CUDA paste-back preview with a fixed outer crop border and no mouth gate.

Use for reviewing isolated single-speaker model trials in the original scene.
Source and generated clips must have identical 25 fps timelines. This preview
re-encodes the generated crop; production should paste the decoded model frames
before their first encode. There is no per-frame source-mouth fallback.
"""
import argparse
from fractions import Fraction
import json
from pathlib import Path
import subprocess


def composite_crop_tensor(source, generated, roi, feather=24):
    import torch
    import torch.nn.functional as F
    x, y, size = roi
    if source.ndim != 4 or generated.ndim != 4 or source.shape[1] != 3 or generated.shape[1] != 3:
        raise ValueError('Expected NCHW RGB batches')
    if source.shape[0] != generated.shape[0] or source.device != generated.device:
        raise ValueError('Mismatched batch size or device')
    if min(x,y) < 0 or size < 2 or x+size > source.shape[-1] or y+size > source.shape[-2] or not 0 < feather < size/2:
        raise ValueError('Invalid square ROI or border feather')
    ramp = torch.arange(size,device=source.device,dtype=torch.float32)
    ramp = torch.minimum(ramp,size-1-ramp).div(feather).clamp(0,1)
    mask = torch.minimum(ramp[:,None],ramp[None,:])[None,None]
    target = F.interpolate(generated.float(),size=(size,size),mode='bilinear',align_corners=False,antialias=True)
    output = source.clone()
    region = source[:,:,y:y+size,x:x+size].float()
    output[:,:,y:y+size,x:x+size] = (target*mask + region*(1-mask)).round().clamp(0,255).to(source.dtype)
    return output


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--generated',type=Path,required=True)
    p.add_argument('--audio',type=Path,required=True)
    p.add_argument('--roi',type=int,nargs=3,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    import torch
    import PyNvVideoCodec as nvc
    from tbdub_trial import probe,nvenc_save,sha256
    if not torch.cuda.is_available(): raise RuntimeError('CUDA is required')
    torch.cuda.set_device(0)
    for path in (args.source,args.generated):
        video=next(s for s in probe(path)['streams'] if s['codec_type']=='video')
        if Fraction(video['avg_frame_rate']) != 25: raise ValueError('Prepare 25 fps clips first')
        if any(float(s.get('rotation',0)) != 0 for s in video.get('side_data_list',[])) or float(video.get('tags',{}).get('rotate',0)):
            raise ValueError('Normalize rotation first')
    def decoder(path):
        return nvc.SimpleDecoder(str(path),gpu_id=0,use_device_memory=True,output_color_type=nvc.OutputColorType.RGBP)
    source,generated=decoder(args.source),decoder(args.generated)
    if len(source) != len(generated): raise ValueError('Source and output frame counts must match')
    def frames():
        count=0
        with torch.inference_mode():
            while count < len(source):
                n=min(4,len(source)-count)
                s,g=source.get_batch_frames(n),generated.get_batch_frames(n)
                if len(s)!=n or len(g)!=n: raise RuntimeError('NVDEC ended early')
                tensors=[torch.stack([torch.from_dlpack(f) for f in batch]) for batch in (s,g)]
                if any(t.device.type!='cuda' for t in tensors): raise RuntimeError('NVDEC is not on CUDA')
                out=composite_crop_tensor(*tensors,args.roi)
                host=out.permute(0,2,3,1).contiguous().cpu().numpy()
                yield from host
                count+=n
    args.output.parent.mkdir(parents=True,exist_ok=True)
    nvenc_save(frames(),args.output.stem,args.output.parent,audio_path=args.audio)
    args.output.with_suffix('.json').write_text(json.dumps({'source_sha256':sha256(args.source),
        'generated_sha256':sha256(args.generated),'audio_sha256':sha256(args.audio),'roi':args.roi,
        'frames':len(source),'policy':'CUDA square crop with fixed 24px outer border; no frame-wise mouth mask or pose gate',
        'preview_reencode':True,'production_approved':False},indent=2))


if __name__=='__main__':main()
