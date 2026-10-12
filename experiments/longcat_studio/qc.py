"""CUDA SyncNet and continuity diagnostics for a new, unpaired performance.

Fixed reference-derived face crops are advisory, not tracked benchmark crops.
Never invent source-relative quality metrics for newly generated motion.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import subprocess


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()


def sync_curve(video_features,audio_features,wave,first,last):
    import torch
    count=min(len(video_features),len(audio_features))
    lo=max(first,15);hi=min(last-4,count-15)
    if hi<=lo:return {'available':False,'reason':'insufficient contextual frames'}
    idx=torch.arange(lo,hi,device='cuda')
    energy=torch.stack([wave[j*640:(j+5)*640].square().mean().sqrt() for j in range(lo,hi)])
    active=energy>energy.max()*.15
    if int(active.sum())<15:return {'available':False,'reason':'insufficient speech'}
    distances=torch.stack([(video_features[idx]-audio_features[idx+shift]).norm(dim=-1)[active].mean()
                           for shift in range(-15,16)])
    best=int(distances.argmin());confidence=float(distances.median()-distances[best])
    return dict(available=True,offset_frames=15-best,offset_seconds=(15-best)/25,
        confidence=confidence,min_distance=float(distances[best]),speech_windows=int(active.sum()),
        distance_by_shift=[float(d) for d in distances],threshold_is_calibrated=False,
        provisional_confidence_flag=confidence>=2.5)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--video',type=Path,required=True);p.add_argument('--results',type=Path,required=True)
    p.add_argument('--assets',type=Path,required=True);p.add_argument('--helper',type=Path,required=True)
    p.add_argument('--timeline',type=Path)
    p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    import torch
    import torch.nn.functional as F
    import torchaudio.functional as AF
    import soundfile as sf
    from decoder import SequentialCudaDecoder
    spec=importlib.util.spec_from_file_location('studio_learned',args.helper)
    helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
    manifest=json.loads((args.assets/'manifest.json').read_text())
    if manifest['policy']!='cuda-video-qc-assets-v1' or manifest['syncnet_revision']!='907c0b579c2e2d83f0eae1b2ac9e720cde4e5623':
        raise ValueError('Unexpected SyncNet revision')
    for name in ('SyncNetModel.py','syncnet_v2.model'):
        if digest(args.assets/name)!=helper.ASSET_HASHES[name]:raise ValueError('SyncNet bytes changed')
    spec=importlib.util.spec_from_file_location('pinned_studio_syncnet',args.assets/'SyncNetModel.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    model=module.S().cuda().eval().requires_grad_(False)
    model.load_state_dict(torch.load(args.assets/'syncnet_v2.model',map_location='cuda',weights_only=True))
    decoder=SequentialCudaDecoder(args.video);total=len(decoder);crops={'S0':[],'S1':[]};differences=[];previous=None
    # Source-reference face positions on the native 1312 x 704 bucket. Large
    # head movement can bias these fixed crops; inspect margin sensitivity.
    regions={'S0':(135,8,248),'S1':(1005,93,250)};position=0
    with torch.inference_mode():
        while position<total:
            batch=decoder.read(min(4,total-position));h,w=batch.shape[-2:]
            for frame in batch:
                if previous is not None:
                    # Exclude the diagram area. This measures pixel motion,
                    # not whether a hand movement is semantically appropriate.
                    delta=(frame.float()-previous.float()).abs()
                    differences.append(torch.stack([delta[:,:,:round(w*.37)].mean(),delta[:,:,round(w*.73):].mean()]))
                previous=frame
            for speaker,(x,y,size) in regions.items():
                x=round(x*w/1312);y=round(y*h/704);size=round(size*w/1312)
                crop=batch[:,:,y:y+size,x:x+size].float()
                crops[speaker].append(F.interpolate(crop,(256,256),mode='bilinear',align_corners=False))
            position+=len(batch)
        changes=torch.stack(differences)
        joins=[93+i*80 for i in range(9) if 93+i*80<total]
        boundaries=[]
        for frame in joins:
            neighborhood=changes[max(0,frame-9):min(len(changes),frame+8)]
            baseline=neighborhood.median(0).values.clamp_min(.01)
            boundaries.append(dict(frame=frame,seconds=frame/25,
                pixel_mae_by_person=changes[frame-1].tolist(),
                ratio_to_local_median=(changes[frame-1]/baseline).tolist()))
        timeline_path=args.timeline or args.results/'audio-timeline.json'
        timeline=json.loads(timeline_path.read_text());reports=[]
        # Check the delivered encoded soundtrack, including any publication
        # timing correction, rather than silently measuring the TTS inputs.
        encoded_audio=args.output.with_suffix('.audio.wav')
        subprocess.run(['ffmpeg','-nostdin','-v','error','-y','-i',str(args.video),
            '-map','0:a:0','-c:a','pcm_f32le',str(encoded_audio)],check=True)
        data,rate=sf.read(encoded_audio,dtype='float32',always_2d=True)
        wave=torch.as_tensor(data,device='cuda').mean(-1)
        if rate!=16000:wave=AF.resample(wave,rate,16000)
        coeff=helper.mfcc(wave);count=min(total-4,coeff.shape[-1]//4-4)
        acoustic=[]
        for i in range(0,count,16):
            acoustic.append(model.forward_aud(torch.stack([coeff[:,j*4:j*4+20][None]
                for j in range(i,min(i+16,count))])))
        af=torch.cat(acoustic)
        for speaker in ('S0','S1'):
            base=torch.cat(crops[speaker]);del crops[speaker]
            for margin in (1.,.9):
                sz=round(256*margin);start=(256-sz)//2
                images=F.interpolate(base[:,:,start:start+sz,start:start+sz],(224,224),mode='bilinear',align_corners=False)[:,[2,1,0]]
                visual=[]
                for i in range(0,count,16):
                    visual.append(model.forward_lip(torch.stack([images[j:j+5].permute(1,0,2,3)
                        for j in range(i,min(i+16,count))])))
                vf=torch.cat(visual)
                for turn in timeline['turns']:
                    first,last=round(turn['start']*25),round(turn['end']*25)
                    if turn['speaker']==speaker and first<total-40:
                        partial=last>total
                        last=min(last,total)
                        reports.append(dict(turn=turn['id'],speaker=speaker,crop_margin=margin,
                            first_frame=first,last_frame=last,partial_turn=partial,
                            **sync_curve(vf,af,wave,first,last)))
                del images,vf
            del base
    report=dict(policy='longcat-new-performance-cuda-review-v1',frames=total,fps=25,
        video_sha256=digest(args.video),syncnet=reports,chunk_boundaries=boundaries,
        encoded_audio_sha256=digest(encoded_audio),timeline_sha256=digest(timeline_path),
        decoder_audit=decoder.audit(),unchanged_person_region_frame_pairs=int((changes.max(-1).values==0).sum()),
        assets_sha256={k:helper.ASSET_HASHES[k] for k in ('SyncNetModel.py','syncnet_v2.model')},
        device='cuda',cpu_neural_offload=False,human_review_required=True,
        limitations=['Fixed source-reference crops, not tracked face crops; head motion can bias offset estimates.',
            'Confidence thresholds are provisional; margin sensitivity and visual listening remain necessary.',
            'Pixel motion at joins is not a perceptual glitch score.',
            'No source-relative quality score: the new performance has no paired original motion.'])
    args.output.write_text(json.dumps(report,indent=2));print(json.dumps(report))


if __name__=='__main__':main()
