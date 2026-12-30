#!/bin/bash
set -eu
cd /data/scene-dec10/scenes/london-e5-v9
mkdir -p motion
docker run --rm --gpus device=1 -v /data/scene-dec10:/work2:ro -v "$PWD:/run-e5" -w /run-e5 \
  -e DISPLAY_PLATE=/work2/scenes/london-e5-v8/V8B.mp4 -e V3_CONTROL=/work2/scenes/london-e5-v8/new85.mp4 -e VERSION=V8C -e OMP_NUM_THREADS=4 \
  wow-gen:trailer python -u motion_render.py /work2/scenes/london-e5-v8/new85.mp4 /work2/out/parth-alpha-85.mkv \
  /work2/scenes/london-e5-v8/V7b.mp4 /work2/relight/nfull85.npz /work2/relight/tfull85.npz \
  /work2/relight/prof/kawaguchi85.json 0 750 motion/London-E5 > motion/render.log 2>&1
