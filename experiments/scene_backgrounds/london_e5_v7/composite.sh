#!/bin/bash
# Run on the XE7740 inside the V7 scene directory after uploading bg.mp4.
set -euo pipefail
base=/data/scene-dec10/scenes/london-e5-v5
cd /data/scene-dec10/scenes/london-e5-v7
echo "2bfc6b9b328512ec9f657331fd9aee32e1fff9157ab9648c7ef1046c0c1fa4c6  $base/new85.mp4" | sha256sum -c -
cp "$base"/{new85.mp4,render.py,passes.py,variants.py,gain.txt,run.sh} .
grep -q 'in "H"}' render.py
grep -q '1 - .5 \* coverage' variants.py
bash run.sh
docker run --rm -v "$PWD:/run-e5" -w /run-e5 wow-gen:trailer python -u finish.py
