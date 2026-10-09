"""Download pinned TBDub variants and shared auxiliary checkpoints."""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    from huggingface_hub import snapshot_download
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--variants',nargs='+',choices=['student','teacher'],default=['student','teacher'])
    args=p.parse_args()
    root=args.output
    root.mkdir(parents=True,exist_ok=True)
    sources=[
        ('TaoLiveAIGC/TBDub','b1ac43698859d35bca475301834be9d6133472e2',
         ['config.json','null_prompt_emb.pt']+[f'tbdub_{v}.safetensors' for v in sorted(set(args.variants))],root),
        ('KlingTeam/X-Dub','c84e9612b7c1160f06ea609882e12efd83cacbbe',['Wan2.2_VAE.safetensors'],root),
        ('facebook/hubert-large-ll60k','ff022d095678a2995f3c49bab18a96a9e553f782',
         ['config.json','preprocessor_config.json','pytorch_model.bin'],root/'hubert-large-ll60k'),
    ]
    manifest=[]
    for repo,revision,names,destination in sources:
        snapshot_download(repo,revision=revision,allow_patterns=names,local_dir=str(destination),max_workers=3)
        files={}
        for name in names:
            path=destination/name
            digest=hashlib.sha256()
            with path.open('rb') as stream:
                for block in iter(lambda:stream.read(8*1024*1024),b''):digest.update(block)
            files[name]={'bytes':path.stat().st_size,'sha256':digest.hexdigest()}
        manifest.append({'repo':repo,'revision':revision,'files':files})
        (root/'download-manifest.json').write_text(json.dumps(manifest,indent=2))
    config=json.loads((root/'config.json').read_text())
    for variant in args.variants:
        expected=config['variants'][variant]
        evidence=manifest[0]['files'][expected['checkpoints'][0]]
        if evidence['bytes']!=expected['checkpoint_size_bytes'] or evidence['sha256']!=expected['checkpoint_sha256']:
            raise RuntimeError(f'{variant} differs from the published checkpoint checksum')
    print(json.dumps(manifest,indent=2))


if __name__=='__main__':main()
