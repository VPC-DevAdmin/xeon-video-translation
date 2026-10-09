"""Download public diagnostic assets; freeze content hashes for each install."""
import argparse
import hashlib
import json
from pathlib import Path
import urllib.request

REVISION='907c0b579c2e2d83f0eae1b2ac9e720cde4e5623'
ASSETS={
 'SyncNetModel.py':f'https://raw.githubusercontent.com/joonson/syncnet_python/{REVISION}/SyncNetModel.py',
 'syncnet_v2.model':'https://www.robots.ox.ac.uk/~vgg/software/lipsync/data/syncnet_v2.model',
 'raft_small.pth':'https://download.pytorch.org/models/raft_small_C_T_V2-01064c6d.pth',
}
HASHES={
 'SyncNetModel.py':'41b85aed0006546cb2d6dc9180c5bc3dac737ab80eff643022e397a349c30c22',
 'syncnet_v2.model':'961e8696f888fce4f3f3a6c3d5b3267cf5b343100b238e79b2659bff2c605442',
 'raft_small.pth':'01064c6dba73b0fc9fc8edf772248560a00a3acfd62ac6677e9eeebad9680e27',
}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,required=True)
    args=parser.parse_args();args.root.mkdir(parents=True,exist_ok=True)
    manifest={'policy':'cuda-video-qc-assets-v1','syncnet_revision':REVISION,'files':{}}
    for name,url in ASSETS.items():
        target=args.root/name;pending=target.with_suffix('.download')
        urllib.request.urlretrieve(url,pending)
        if pending.stat().st_size==0:raise RuntimeError('Empty diagnostic download')
        sha=hashlib.sha256(pending.read_bytes()).hexdigest()
        if sha!=HASHES[name]:raise RuntimeError('Pinned diagnostic asset hash differs: '+name)
        pending.replace(target);manifest['files'][name]={'sha256':sha,'url':url}
    (args.root/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print(json.dumps(manifest,indent=2))


if __name__=='__main__':main()
