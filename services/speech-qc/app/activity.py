"""Pinned TorchScript speech activity on CUDA; boundaries are diagnostics only."""
import hashlib
from pathlib import Path

POLICY = 'silero-cuda-activity-v1'
REVISION = '5cd7945676eb32225748052e2e6a0580e4686a08'
SHA256 = 'e1122837f4154c511485fe0b9c64455f7b929c96fbb8d79fbdb336383ebd3720'
_model = None


def intervals(probabilities, seconds, step=.032):
    """Hysteresis, 96 ms minimum speech and 160 ms silence, with 30 ms pads."""
    result, start, quiet = [], None, None
    for i, p in enumerate(probabilities):
        time = i * step
        if p >= .5:
            if start is None:
                start = time
            quiet = None
        elif p < .35 and start is not None:
            quiet = time if quiet is None else quiet
            if time + step - quiet >= .16 - 1e-8:
                if quiet - start >= .096 - 1e-8:
                    result.append({'start': max(0, start-.03), 'end': min(seconds, quiet+.03)})
                start, quiet = None, None
    if start is not None:
        end = quiet if quiet is not None else seconds
        if end-start >= .096 - 1e-8:
            result.append({'start': max(0, start-.03), 'end': min(seconds, end+.03)})
    return [{k: round(v, 4) for k,v in row.items()} for row in result]


def measure(path, start=0., end=None):
    global _model
    import soundfile as sf
    import torch
    import torchaudio.functional as audio_ops
    if not torch.cuda.is_available():
        raise RuntimeError('Speech activity requires CUDA; CPU fallback is disabled')
    if _model is None:
        model_path = Path('/models/silero-vad-v6.2.3.jit')
        if hashlib.sha256(model_path.read_bytes()).hexdigest() != SHA256:
            raise RuntimeError('Unexpected speech-activity model checksum')
        _model = torch.jit.load(str(model_path), map_location='cuda:0').eval()
        if any(p.device.type != 'cuda' for p in _model.parameters()):
            raise RuntimeError('Speech-activity model offloaded from CUDA')
    info = sf.info(path)
    end = info.duration if end is None else min(end, info.duration)
    if not 0 <= start < end or end-start > 45:
        raise ValueError('Speech activity requires a valid audio interval up to 45 seconds')
    data, rate = sf.read(path, start=round(start*info.samplerate), stop=round(end*info.samplerate), dtype='float32', always_2d=True)
    with torch.inference_mode():
        audio = torch.as_tensor(data, device='cuda').mean(-1)
        if not torch.isfinite(audio).all():
            raise ValueError('Nonfinite audio')
        if rate != 16000:
            audio = audio_ops.resample(audio, rate, 16000)
        _model.reset_states()
        probabilities = []
        for i in range(0, len(audio), 512):
            chunk = audio[i:i+512]
            if len(chunk)<512:
                chunk = torch.nn.functional.pad(chunk, (0, 512-len(chunk)))
            probabilities.append(_model(chunk, 16000).reshape(()))
        values = torch.stack(probabilities).cpu().tolist()
    return {'policy': POLICY, 'revision': REVISION, 'model_sha256': SHA256,
        'audio_sha256': hashlib.sha256(Path(path).read_bytes()).hexdigest(),
        'start_seconds': start, 'end_seconds': end, 'seconds': len(data)/rate,
        'intervals': intervals(values, len(data)/rate),
        'devices': {'vad': 'cuda', 'resampler': 'cuda'}, 'cpu_offload': False}
