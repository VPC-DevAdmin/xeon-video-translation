"""Compare the CUDA audio frontend with the pinned reference DSP formula."""
import argparse
import json
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--whisper',type=Path,required=True);p.add_argument('--audio',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    import torch
    import torch.nn.functional as F
    import torchaudio.functional as AF
    import soundfile as sf
    import pyloudnorm as pyln
    from transformers import AutoFeatureExtractor
    from native_audio import normalize_conditioning
    from render import digest
    fx=AutoFeatureExtractor.from_pretrained(args.whisper,local_files_only=True)
    data,rate=sf.read(args.audio,dtype='float32',always_2d=True)
    wave=torch.as_tensor(data,device='cuda').mean(-1)
    if rate!=16000:wave=AF.resample(wave,rate,16000)
    wave=normalize_conditioning(wave)
    # Host reference calculations are test evidence, not the inference path.
    loudness=pyln.Meter(16000).integrated_loudness(wave.cpu().numpy())
    peak=0.;mean=0.;chunks=0
    with torch.inference_mode():
        for first in range(0,len(wave),480000):
            chunk=F.pad(wave[first:first+480000],(0,max(0,480000-len(wave[first:first+480000]))))
            spec=torch.stft(chunk,fx.n_fft,fx.hop_length,window=torch.hann_window(fx.n_fft,device='cuda'),return_complex=True)
            mel=(torch.as_tensor(fx.mel_filters.T,dtype=torch.float32,device='cuda')@spec[...,:-1].abs().square()).clamp_min(1e-10).log10()
            actual=((torch.maximum(mel,mel.max()-8.)+4.)/4.)[None]
            expected=fx(chunk.cpu().numpy(),sampling_rate=16000,return_tensors='pt').input_features.cuda()
            error=(actual-expected).abs();peak=max(peak,float(error.max()));mean+=float(error.mean());chunks+=1
            # CPU/CUDA FFT rounding differs before the log near the floor.
            # This bound is far below BF16 conditioning quantization.
            torch.testing.assert_close(actual,expected,atol=1e-4,rtol=1e-4)
    report=dict(policy='longcat-cuda-reference-audio-frontend-v1',audio_sha256=digest(args.audio),
        conditioning_loudness_lufs=float(loudness),target_lufs=-23.,chunks=chunks,
        feature_max_abs_error=peak,feature_mean_abs_error=mean/chunks,
        parity_atol=1e-4,parity_rtol=1e-4,
        inference_processing_device='cuda',reference_dsp_device='cpu',
        neural_models_used=False,scope='DSP parity; not a human naturalness or whole-video score')
    args.output.write_text(json.dumps(report,indent=2));print(json.dumps(report))


if __name__=='__main__':main()
