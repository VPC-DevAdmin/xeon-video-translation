"""Neural quality, confident pitch holds and waveform repetition on CUDA.

Estimates cannot certify naturalness. No script, speaker name or video ID is
used. Complete utterances are assessed; signal analysis never edits audio.
"""
import hashlib
from pathlib import Path
import time

POLICY = 'cuda-speech-quality-v1'
MOS_SHA = 'b18b3ac60227267cfb91e5d00ce22cc7b73716fd92f269484da1446e27031a40'
PITCH_SHA = 'b9aeaeb673436eeda50ceafd632aa681aa63417e52eae4207503d180c9b10015'
_engine = None


def checkpoint(path, expected):
    if hashlib.sha256(Path(path).read_bytes()).hexdigest() != expected:
        raise RuntimeError('Unexpected speech quality checkpoint')


def pitch_statistics(f0, voiced):
    import torch
    selected = f0[voiced]
    quantiles = torch.quantile(selected, torch.tensor([.1,.5,.9], device=f0.device)) if selected.numel() else torch.zeros(3, device=f0.device)
    semitones = 12*torch.log2(f0.clamp_min(60))
    holds=[]
    # Check the entire window range; a slowly descending question is not flat.
    for size in range(5, min(151, len(f0)+1), 5):
        windows=semitones.unfold(0,size,1)
        flat=voiced.unfold(0,size,1).all(-1) & ((windows.amax(-1)-windows.amin(-1))<=.5)
        holds.append(torch.where(flat.any(), size*.01, 0.))
    longest=torch.stack(holds).amax() if holds else torch.zeros((),device=f0.device)
    values=torch.cat([quantiles, longest.reshape(1), voiced.float().sum().reshape(1)*.01]).cpu().tolist()
    return dict(zip(('p10_hz','median_hz','p90_hz','flat_pitch_seconds','voiced_seconds'),values))


def repetition_statistics(wave):
    import torch
    if len(wave)<8000:
        return {'repeat_fraction':0.,'repeat_lag_seconds':0.}
    windows=wave.unfold(0,960,160)
    centered=windows-windows.mean(-1,keepdim=True)
    energy=centered.square().mean(-1).sqrt()
    normalized=centered/centered.norm(dim=-1,keepdim=True).clamp_min(1e-8)
    fractions=[]
    for lag in range(8,min(36,len(windows)//3)):
        good=(energy[:-lag]>energy.max()*.12)&(energy[lag:]>energy.max()*.12)
        cosine=(normalized[:-lag]*normalized[lag:]).sum(-1)
        # Three consecutive matching blocks, not one coincidentally alike vowel.
        repeat=good & (cosine>.995)
        chain=repeat[:-2*lag]&repeat[lag:-lag]&repeat[2*lag:]
        fractions.append(chain.float().mean())
    if not fractions:return {'repeat_fraction':0.,'repeat_lag_seconds':0.}
    values=torch.stack(fractions);idx=values.argmax()
    result=torch.stack([values[idx],(idx+8)*.01]).cpu().tolist()
    return dict(zip(('repeat_fraction','repeat_lag_seconds'),result))


class Engine:
    def __init__(self):
        import torch
        import torch.nn.functional as F
        import distillmos,torchfcpe
        if not torch.cuda.is_available():raise RuntimeError('Speech quality requires CUDA; CPU fallback disabled')
        checkpoint(Path(distillmos.__file__).parent/'weights/distill_mos_v7.pt', MOS_SHA)
        checkpoint(Path(torchfcpe.__file__).parent/'assets/fcpe_c_v001.pt', PITCH_SHA)
        self.mos=distillmos.ConvTransformerSQAModel().to('cuda').eval()
        self.pitch=torchfcpe.spawn_bundled_infer_model('cuda').eval()
        # Upstream creates a CPU Hann window and copies it on each call. Keep
        # an equivalent window on CUDA, alongside the convolutional frontend.
        class CudaFrontend(torch.nn.Module):
            def __init__(self, frontend):
                super().__init__();self.network=frontend.cnn
                self.register_buffer('window',torch.hann_window(320,device='cuda'))
            def forward(self,x):
                x=F.pad(x,(80,80),mode='reflect')
                spec=torch.view_as_real(torch.stft(x,n_fft=320,hop_length=160,win_length=320,
                    center=False,return_complex=True,window=self.window))
                magnitude=spec.square().sum(-1,keepdim=True).sqrt().clamp_min(1e-12)
                return self.network((magnitude**.3*spec/magnitude).permute(0,3,1,2)).flatten(1,-2)
        self.mos.cnn=CudaFrontend(self.mos.cnn).eval()
        self.offsets=torch.arange(9,device='cuda').reshape(1,1,9)
        self.audit()

    def audit(self):
        for model in [self.mos,self.pitch]:
            if any(t.device.type!='cuda' for t in list(model.parameters())+list(model.buffers())):
                raise RuntimeError('Speech quality model or frontend offloaded from CUDA')
        return {name:'cuda' for name in ('mos','pitch','spectrogram','resampler','waveform_diagnostics')}

    def measure(self,path,start=0.,end=None):
        import torch
        import soundfile as sf
        import torchaudio.functional as audio
        began=time.perf_counter();info=sf.info(path)
        end=info.duration if end is None else min(end,info.duration)
        if not 0<=start<end or end-start>45:raise ValueError('Quality analysis requires a valid utterance up to 45 seconds')
        data,rate=sf.read(path,start=round(start*info.samplerate),stop=round(end*info.samplerate),dtype='float32',always_2d=True)
        self.audit()
        with torch.inference_mode():
            wave=torch.as_tensor(data,device='cuda').mean(-1)
            if not torch.isfinite(wave).all() or not wave.abs().max()>1e-7:raise ValueError('Empty, silent or nonfinite speech')
            if rate!=16000:wave=audio.resample(wave,rate,16000)
            mos=float(self.mos(wave[None]).reshape(()))
            mel=self.pitch.wav2mel(wave[None,:,None],16000)
            latent=self.pitch.model(mel)
            confidence,maximum=latent.max(-1,keepdim=True)
            indices=(maximum-4+self.offsets).clamp(0,self.pitch.model.out_dims-1)
            cents=self.pitch.model.cent_table[None,None,:].expand_as(latent)
            local=latent.gather(-1,indices)
            decoded=(cents.gather(-1,indices)*local).sum(-1)/local.sum(-1).clamp_min(1e-9)
            f0=torch.where(confidence.squeeze(-1)>.03,10*2**(decoded/1200),0).reshape(-1)
            size=len(f0)*160
            energy=torch.nn.functional.pad(wave,(0,max(0,size-len(wave))))[:size].reshape(-1,160).square().mean(-1).sqrt()
            voiced=(f0>=60)&(f0<=650)&(energy>energy.max()*.1)
            pitch=pitch_statistics(f0,voiced)
            repeated=repetition_statistics(wave)
            clipping=float((wave.abs()>=.999).float().mean())
            clicks=float((wave.diff().abs()>.7).float().mean()) if len(wave)>1 else 0.
        self.audit()
        return {'policy':POLICY,'mos_model_sha256':MOS_SHA,'pitch_model_sha256':PITCH_SHA,
            'audio_sha256':hashlib.sha256(Path(path).read_bytes()).hexdigest(),
            'start_seconds':start,'end_seconds':end,'seconds':len(data)/rate,
            'estimated_mos':mos,'mos_supported_language':'en','mos_is_human_rating':False,
            'pitch':pitch,'repetition':repeated,'clipping_fraction':clipping,'click_fraction':clicks,
            'devices':self.audit(),'cpu_offload':False,'analysis_seconds':round(time.perf_counter()-began,4)}


def measure(path,start=0.,end=None):
    global _engine
    if _engine is None:_engine=Engine()
    return _engine.measure(path,start,end)
