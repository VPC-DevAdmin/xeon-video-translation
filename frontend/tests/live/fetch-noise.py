"""Fetch only the pinned, attributed MUSAN subset used by live tests."""
import argparse,hashlib,json,urllib.request
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args()
manifest=Path(__file__).with_name('noise-sources.json');sources=json.loads(manifest.read_text());out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
for entry in sources['files']:
    dest=out/entry['file']
    data=dest.read_bytes() if dest.exists() else urllib.request.urlopen(entry['url'],timeout=60).read()
    if hashlib.sha256(data).hexdigest()!=entry['sha256']:raise RuntimeError('Hash mismatch: '+entry['file'])
    dest.write_bytes(data)
(out/'sources.json').write_text(manifest.read_text())
