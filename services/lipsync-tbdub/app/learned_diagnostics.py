"""CUDA audiovisual and motion diagnostics. Never smooth or splice frames."""
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import time

POLICY='cuda-video-qc-v1'
ASSET_HASHES={
    'SyncNetModel.py':'41b85aed0006546cb2d6dc9180c5bc3dac737ab80eff643022e397a349c30c22',
    'syncnet_v2.model':'961e8696f888fce4f3f3a6c3d5b3267cf5b343100b238e79b2659bff2c605442',
    'raft_small.pth':'01064c6dba73b0fc9fc8edf772248560a00a3acfd62ac6677e9eeebad9680e27',
}
_engine=None


def mfcc(wave):
    """python_speech_features defaults, using Torch FFT/DCT on wave's device."""
    import torch
    import torch.nn.functional as F
    wave=wave.double()*32768
    signal=torch.cat([wave[:1],wave[1:]-.97*wave[:-1]])
    length=400;hop=160;count=max(1,1+math.ceil((len(signal)-length)/hop))
    frames=F.pad(signal,(0,max(0,(count-1)*hop+length-len(signal)))).unfold(0,length,hop)
    power=torch.fft.rfft(frames,n=512).abs().square()/512
    energy=power.sum(-1).clamp_min(torch.finfo(torch.float64).eps)
    melmax=2595*math.log10(1+8000/700)
    bins=torch.floor(513*(700*(10**(torch.linspace(0,melmax,28,device=wave.device,dtype=torch.float64)/2595)-1))/16000)
    frequencies=torch.arange(257,device=wave.device,dtype=torch.float64)
    ramps=torch.minimum((frequencies[None]-bins[:-2,None])/(bins[1:-1]-bins[:-2])[:,None],
        (bins[2:,None]-frequencies[None])/(bins[2:]-bins[1:-1])[:,None]).clamp_min(0)
    logged=(power@ramps.T).clamp_min(torch.finfo(torch.float64).eps).log()
    n=torch.arange(26,device=wave.device,dtype=torch.float64)+.5
    k=torch.arange(13,device=wave.device,dtype=torch.float64)
    basis=torch.cos(math.pi*k[:,None]*n[None]/26)*math.sqrt(2/26);basis[0]/=math.sqrt(2)
    features=logged@basis.T
    features*=1+11*torch.sin(math.pi*k/22)
    features[:,0]=energy.log()
    return features.T.float()


def warp(image,flow):
    import torch
    import torch.nn.functional as F
    n,_,h,w=image.shape
    y,x=torch.meshgrid(torch.arange(h,device=image.device),torch.arange(w,device=image.device),indexing='ij')
    grid=torch.stack([2*(x[None]+flow[:,0])/(w-1)-1,2*(y[None]+flow[:,1])/(h-1)-1],-1)
    valid=(grid.abs()<=1).all(-1)[:,None]
    return F.grid_sample(image,grid,align_corners=True,padding_mode='border'),valid


class Engine:
    def __init__(self):
        import torch
        from torchvision.models.optical_flow import raft_small
        if not torch.cuda.is_available():raise RuntimeError('Learned video checks require CUDA')
        root=Path(os.environ.get('VIDEO_QC_MODEL_DIR','/models/video-qc-oct9'))
        manifest=json.loads((root/'manifest.json').read_text())
        if manifest['policy']!='cuda-video-qc-assets-v1' or manifest['syncnet_revision']!='907c0b579c2e2d83f0eae1b2ac9e720cde4e5623':
            raise RuntimeError('Unexpected video diagnostic assets')
        for name in ('SyncNetModel.py','syncnet_v2.model','raft_small.pth'):
            if manifest['files'][name]['sha256']!=ASSET_HASHES[name] or hashlib.sha256((root/name).read_bytes()).hexdigest()!=ASSET_HASHES[name]:
                raise RuntimeError('Video diagnostic asset checksum mismatch: '+name)
        spec=importlib.util.spec_from_file_location('pinned_syncnet',root/'SyncNetModel.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        self.sync=module.S().cuda().eval()
        self.sync.load_state_dict(torch.load(root/'syncnet_v2.model',map_location='cuda',weights_only=True),strict=True)
        self.flow=raft_small(weights=None).cuda().eval()
        self.flow.load_state_dict(torch.load(root/'raft_small.pth',map_location='cuda',weights_only=True),strict=True)
        self.manifest=manifest

    def evaluate(self,generated,reference,audio,first,last,*,audio_start_frame=0,audio_frames=None):
        import torch
        import torch.nn.functional as F
        import torchaudio.functional as audio_ops
        import soundfile as sf
        for model in (self.sync,self.flow):
            if any(p.device.type!='cuda' for p in list(model.parameters())+list(model.buffers())):
                raise RuntimeError('Video diagnostic model offloaded from CUDA')
        if generated.device.type!='cuda' or reference.device.type!='cuda':raise RuntimeError('Video diagnostics need CUDA crops')
        started=time.perf_counter()
        rate=sf.info(audio).samplerate
        data,rate=sf.read(audio,dtype='float32',always_2d=True,
            start=round(audio_start_frame*rate/25),
            frames=-1 if audio_frames is None else round(audio_frames*rate/25))
        if not len(data):raise ValueError('Diagnostic audio range is empty')
        wave=torch.as_tensor(data,device='cuda').mean(-1)
        if rate!=16000:wave=audio_ops.resample(wave,rate,16000)
        coeff=mfcc(wave)
        count=min(len(generated)-4,coeff.shape[-1]//4-4)
        sync=None
        with torch.inference_mode():
            if count>=31:
                images=F.interpolate(generated.float(),(224,224),mode='bilinear',align_corners=False)[:,[2,1,0]]
                vf=[];af=[]
                for i in range(0,count,12):
                    indices=range(i,min(i+12,count))
                    video=torch.stack([images[j:j+5].permute(1,0,2,3) for j in indices])
                    acoustic=torch.stack([coeff[:,j*4:j*4+20][None] for j in indices])
                    vf.append(self.sync.forward_lip(video));af.append(self.sync.forward_aud(acoustic))
                vf,af=torch.cat(vf),torch.cat(af)
                lo=max(first,15);hi=min(last-4,count-15)
                if hi>lo:
                    idx=torch.arange(lo,hi,device='cuda')
                    energy=torch.stack([wave[j*640:(j+5)*640].square().mean().sqrt() for j in range(lo,hi)])
                    active=energy>energy.max()*.15
                    if int(active.sum())>=15:
                        distance=torch.stack([(vf[idx]-af[idx+shift]).norm(dim=-1)[active].mean() for shift in range(-15,16)])
                        best=distance.argmin();confidence=distance.median()-distance[best]
                        motion=(images[lo+1:hi+1,:,100:190,55:170]-images[lo:hi,:,100:190,55:170]).abs().mean()
                        sync={'offset_frames':15-int(best),'offset_seconds':(15-int(best))/25,
                            'confidence':float(confidence),'min_distance':float(distance[best]),
                            'speech_windows':int(active.sum()),'mouth_motion':float(motion),
                            'reliable':float(confidence)>=2.5 and float(motion)>.15,
                            'threshold_is_calibrated':False}
            residuals=[]
            # Sample at most 48 pairs; upper-face source motion is the baseline.
            pairs=torch.linspace(max(0,first-1),max(first,last-2),min(48,max(0,last-first-1)),device='cuda').long().unique()
            for offset in range(0,len(pairs),2):
                index=pairs[offset:offset+2]
                a=F.interpolate(reference[index].float()/255,(256,256),mode='bilinear',align_corners=False)
                b=F.interpolate(reference[index+1].float()/255,(256,256),mode='bilinear',align_corners=False)
                forward=self.flow(a*2-1,b*2-1,num_flow_updates=8)[-1]
                backward=self.flow(b*2-1,a*2-1,num_flow_updates=8)[-1]
                back,valid=warp(backward,forward)
                valid &= (forward+back).norm(dim=1,keepdim=True)<1.5
                mask=torch.zeros_like(valid);mask[:,:,:100]=True;valid &= mask
                ga=F.interpolate(generated[index].float()/255,(256,256),mode='bilinear',align_corners=False)
                gb=F.interpolate(generated[index+1].float()/255,(256,256),mode='bilinear',align_corners=False)
                wg,_=warp(gb,forward);wr,_=warp(b,forward)
                excess=((ga-wg).abs().mean(1,keepdim=True)-(a-wr).abs().mean(1,keepdim=True)).clamp_min(0)
                if bool(valid.any()):residuals.append(excess[valid].mean())
        return {'policy':POLICY,'sync':sync,'flow_excess_mean':float(torch.stack(residuals).mean()) if residuals else None,
            'devices':{'syncnet':'cuda','mfcc':'cuda','resampler':'cuda','raft':'cuda','warp':'cuda'},
            'asset_sha256':{k:v['sha256'] for k,v in self.manifest['files'].items()},
            'cpu_offload':False,'calibrated':False,'perceptual_rating':False,'seconds':time.perf_counter()-started}


def evaluate(*args,**kwargs):
    global _engine
    if _engine is None:_engine=Engine()
    return _engine.evaluate(*args,**kwargs)
