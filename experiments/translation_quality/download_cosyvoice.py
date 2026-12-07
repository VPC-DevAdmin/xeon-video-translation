"""Download an immutable CosyVoice3 checkpoint and seal its inference files."""
import hashlib
import json
from pathlib import Path
import sys
from huggingface_hub import snapshot_download

REVISION = '29e01c4e8d000f4bcd70751be16fa94bf3d85a18'
FILES = ['campplus.onnx', 'speech_tokenizer_v3.onnx', 'llm.pt', 'llm.rl.pt', 'flow.pt', 'hift.pt', 'cosyvoice3.yaml', 'CosyVoice-BlankEN/*']

def main():
    root = Path(sys.argv[1])
    snapshot_download('FunAudioLLM/Fun-CosyVoice3-0.5B-2512', revision=REVISION,
                      local_dir=root, allow_patterns=FILES)
    hashes = {str(path.relative_to(root)):hashlib.sha256(path.read_bytes()).hexdigest()
              for path in sorted(root.rglob('*')) if path.is_file() and '.cache' not in path.parts and path.name != 'download-manifest.json'}
    for name in FILES[:-1]:
        if name not in hashes:
            raise RuntimeError(f'Missing model file: {name}')
    (root/'download-manifest.json').write_text(json.dumps({'model':'FunAudioLLM/Fun-CosyVoice3-0.5B-2512',
        'revision':REVISION, 'files':hashes}, indent=2))

if __name__ == '__main__':
    main()
