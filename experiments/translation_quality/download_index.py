"""Provision pinned IndexTTS2.5 and auxiliary weights before offline trials."""
import argparse
import hashlib
import json
from pathlib import Path

SOURCE_REVISION='d9e41aac89fd00b3d71497fddb287b7f24613712'
MODEL_REVISION='c39ce5ba981572cb187443877ff559dfb246ce63'
REPOS=[('IndexTeam/IndexTTS-2.5',MODEL_REVISION,'',None),
       ('facebook/w2v-bert-2.0','da985ba0987f70aaeb84a80f2851cfac8c697a7b','hf_cache/w2v-bert-2.0',None),
       ('funasr/campplus','e4b6ede7ce16997aff4ae69fbca1f0175e2afede','hf_cache',['campplus_cn_common.bin']),
       ('nvidia/bigvgan_v2_22khz_80band_256x','633ff708ed5b74903e86ff1298cf4a98e921c513',
        'hf_cache/bigvgan',['config.json','bigvgan_generator.pt'])]


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(8<<20),b''):h.update(block)
    return h.hexdigest()


def main():
    from huggingface_hub import snapshot_download
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();root=args.output.resolve()
    if root.exists():raise SystemExit('Use a fresh model directory; do not merge snapshots')
    pending=root.with_name(root.name+'.downloading')
    if pending.exists():raise SystemExit('Interrupted download exists; inspect it before retrying')
    pending.mkdir(parents=True)
    for repo,rev,subdir,patterns in REPOS:
        snapshot_download(repo,revision=rev,local_dir=pending/subdir,allow_patterns=patterns,
            ignore_patterns=['qwen0.6bemo4-merge/**'] if repo=='IndexTeam/IndexTTS-2.5' else None)
    files={str(p.relative_to(pending)):digest(p) for p in pending.rglob('*') if p.is_file() and '.cache' not in p.parts}
    (pending/'download-manifest.json').write_text(json.dumps({'source_revision':SOURCE_REVISION,
        'model_revision':MODEL_REVISION,'repositories':[{'repo':r,'revision':v,'subdir':d} for r,v,d,_ in REPOS],
        'files':files},indent=2))
    pending.replace(root);print(root)


if __name__=='__main__':main()
