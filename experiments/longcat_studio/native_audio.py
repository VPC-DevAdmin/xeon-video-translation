"""CUDA audio conditioning; the native-rate playback master is never edited."""
import math


def normalize_conditioning(wave, rate=16000):
    import torch
    import torchaudio
    import pyloudnorm as pyln
    if wave.device.type != 'cuda' or wave.ndim != 1:
        raise ValueError('Conditioning requires mono CUDA audio')
    meter = pyln.Meter(rate)
    filtered = wave.double()
    # Only constant filter coefficients are constructed on the host.
    for f in meter._filters.values():
        filtered = torchaudio.functional.lfilter(filtered,
            torch.as_tensor(f.a, dtype=torch.float64, device=wave.device),
            torch.as_tensor(f.b, dtype=torch.float64, device=wave.device), clamp=False)
    block = round(.4 * rate); step = round(.1 * rate)
    blocks = filtered.unfold(0, block, step).square().mean(-1)
    loudness = -.691 + 10 * blocks.clamp_min(1e-30).log10()
    absolute = loudness >= -70
    if not absolute.any(): return wave
    relative = -.691 + 10 * blocks[absolute].mean().log10() - 10
    selected = absolute & (loudness > relative)
    integrated = -.691 + 10 * blocks[selected].mean().log10()
    if not torch.isfinite(integrated) or integrated.abs() > 100: return wave
    return wave * torch.pow(torch.tensor(10., device=wave.device), (-23 - integrated.float()) / 20)


def whisper_embeddings(pipe, wave, fps=25):
    import torch
    import torch.nn.functional as F
    if wave.device.type != 'cuda' or wave.ndim != 1:
        raise ValueError('Whisper conditioning requires mono CUDA audio')
    wave = normalize_conditioning(wave)
    length = int(wave.numel() / 16000 * fps)
    fx = pipe.audio_feature_extractor
    filters = torch.as_tensor(fx.mel_filters.T, dtype=torch.float32, device='cuda')
    window = torch.hann_window(fx.n_fft, device='cuda')
    hidden = []
    with torch.inference_mode():
        for first in range(0, wave.numel(), 480000):
            chunk = wave[first:first+480000]
            chunk = F.pad(chunk, (0, 480000 - chunk.numel()))
            spec = torch.stft(chunk, fx.n_fft, fx.hop_length, window=window, return_complex=True)
            power = spec[..., :-1].abs().square()
            mel = (filters @ power).clamp_min(1e-10).log10()
            mel = torch.maximum(mel, mel.max() - 8.)
            features = ((mel + 4.) / 4.)[None].to(pipe.audio_encoder.dtype)
            hs = pipe.audio_encoder.encoder(features, output_hidden_states=True).hidden_states
            hidden.append(torch.stack(hs, dim=2))
        prompts = torch.cat(hidden, dim=1)[:, :length*2]
        groups = [prompts[:,:,i:i+8].mean(2) for i in (0,8,16,24)] + [prompts[:,:,32]]
        return torch.stack([F.interpolate(g.transpose(1,2), size=length, mode='linear',
            align_corners=True).transpose(1,2) for g in groups], dim=2)[0]
