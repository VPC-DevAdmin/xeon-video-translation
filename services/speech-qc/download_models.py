"""Fetch the exact speech-QC snapshots and record checksums for offline loading.

Run in a one-off speech-QC container with the models volume mounted writable.
Serving containers keep that volume read-only.
"""
import argparse
import hashlib
import json
from pathlib import Path
import urllib.request

VAD_REVISION = '5cd7945676eb32225748052e2e6a0580e4686a08'
VAD_SHA256 = 'e1122837f4154c511485fe0b9c64455f7b929c96fbb8d79fbdb336383ebd3720'

SNAPSHOTS = (
    ('Qwen/Qwen3-ASR-1.7B', '7278e1e70fe206f11671096ffdd38061171dd6e5', 'qwen3-asr-oct8'),
    ('Qwen/Qwen3-ForcedAligner-0.6B', 'c7cbfc2048c462b0d63a45797104fc9db3ad62b7', 'qwen3-align-oct8'),
)


def download(model_root):
    from huggingface_hub import snapshot_download
    for repo, revision, directory in SNAPSHOTS:
        root = Path(snapshot_download(repo, revision=revision, local_dir=model_root / directory))
        checks = {}
        for file in root.rglob('*'):
            if not file.is_file() or '.cache' in file.parts or file.name in {'verified-model.json', 'verified-model.json.tmp'}:
                continue
            sha = hashlib.sha256()
            with file.open('rb') as stream:
                for block in iter(lambda: stream.read(8 << 20), b''):
                    sha.update(block)
            checks[str(file.relative_to(root))] = sha.hexdigest()
        if not checks or 'config.json' not in checks or not any(name.endswith('.safetensors') for name in checks):
            raise RuntimeError(f'Incomplete snapshot: {repo}')
        temporary = root / 'verified-model.json.tmp'
        temporary.write_text(json.dumps({'repo': repo, 'revision': revision, 'sha256': checks}, indent=2))
        temporary.replace(root / 'verified-model.json')
        print(repo, revision, 'verified', len(checks), 'files', flush=True)
    vad = model_root/'silero-vad-v6.2.3.jit'
    if not vad.exists() or hashlib.sha256(vad.read_bytes()).hexdigest() != VAD_SHA256:
        temporary = vad.with_suffix('.tmp')
        urllib.request.urlretrieve(f'https://raw.githubusercontent.com/snakers4/silero-vad/{VAD_REVISION}/src/silero_vad/data/silero_vad.jit', temporary)
        if hashlib.sha256(temporary.read_bytes()).hexdigest() != VAD_SHA256:
            temporary.unlink(missing_ok=True)
            raise RuntimeError('Speech-activity model checksum failed')
        temporary.replace(vad)
    print('Silero speech activity', VAD_REVISION, 'checksum verified', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-root', type=Path, default=Path('/models'))
    download(parser.parse_args().model_root)
