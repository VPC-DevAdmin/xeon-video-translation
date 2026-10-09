"""Download and seal exact MOSS model/code revisions before offline deployment."""
import hashlib
import json
from pathlib import Path
from huggingface_hub import snapshot_download

REPOSITORIES=[('OpenMOSS-Team/MOSS-TTS-v1.5','cdd3b911b1585e3f2dbc7775ef10f9926f58850a','/models/moss-tts-v1.5-oct8'),
              ('OpenMOSS-Team/MOSS-Audio-Tokenizer','3cd226ba2947efa357ef453bcad111b6eafba782','/models/moss-codec-oct8')]

if __name__=='__main__':
    for repo,revision,directory in REPOSITORIES:
        root=Path(snapshot_download(repo,revision=revision,local_dir=directory))
        files={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest()
               for p in root.rglob('*') if p.is_file() and '.cache' not in p.parts and p.name!='download-manifest.json'}
        (root/'download-manifest.json').write_text(json.dumps({'repo':repo,'revision':revision,'files':files},indent=2))
