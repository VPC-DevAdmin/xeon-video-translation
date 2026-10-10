"""SeamlessM4T reference features with Torch FFT on the waveform's device."""


def features(wave, window, mel_filters, stride=2):
    import torch
    import torch.nn.functional as F
    if wave.ndim!=2 or len(wave)!=1 or wave.shape[1]<560 or stride!=2:
        raise ValueError('Expected one nonempty 16 kHz reference waveform')
    if not bool(torch.isfinite(wave).all()):raise ValueError('Nonfinite reference audio')
    frames=(wave[0].double()*32768).unfold(0,400,160)
    frames=frames-frames.mean(-1,keepdim=True)
    frames=torch.cat([frames[:,:1]*(1-.97),frames[:,1:]-.97*frames[:,:-1]],-1)
    # Match the reference frontend's complex64 storage and float32 log banks.
    spectrum=torch.fft.rfft(frames*window.to(wave.device,dtype=torch.float64),n=512).to(torch.complex64).to(torch.complex128).abs().square()
    bank=(spectrum@mel_filters.to(wave.device,dtype=torch.float64)).clamp_min(1.192092955078125e-7).log().float()
    bank=(bank-bank.mean(0))/torch.sqrt(bank.var(0,unbiased=True)+1e-7)
    n=len(bank)//stride*stride
    values=bank[:n].reshape(1,n//stride,-1).float()
    return {'input_features':values,'attention_mask':torch.ones((1,n//stride),device=wave.device,dtype=torch.long)}


class CudaFeatures:
    def __init__(self, original):
        import torch
        if original.sampling_rate!=16000 or original.stride!=2 or original.num_mel_bins!=80:
            raise RuntimeError('Unexpected SeamlessM4T feature configuration')
        self.window=torch.as_tensor(original.window,device='cuda')
        self.mel_filters=torch.as_tensor(original.mel_filters,device='cuda')

    def __call__(self,wave,*,sampling_rate,return_tensors):
        if wave.device.type!='cuda' or sampling_rate!=16000 or return_tensors!='pt':
            raise RuntimeError('Index reference frontend requires CUDA 16 kHz tensors')
        return features(wave,self.window,self.mel_filters)
