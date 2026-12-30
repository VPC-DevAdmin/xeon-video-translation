#!/usr/bin/env bash
# Run from the directory containing passes.py, run.sh and v3.patch.
set -euo pipefail
root=${SCENE_ROOT:-/data/scene-dec10}
v3="$root/scenes/kawa-c85-r21"
patch -s -o render_v4.py "$v3/locked_comp.py" < v3.patch
docker run --rm --gpus "device=${GPU:-1}" -v "$root:/work2:ro" -v "$PWD:/run-v4" \
  -w /run-v4 -e DISPLAY_PLATE=/work2/scenes/kawa-c85-r21/scene21.mp4 \
  -e V3_CONTROL=/work2/scenes/kawa-c85-r21/kawaguchi-v3.mp4 \
  -e OMP_NUM_THREADS=4 wow-gen:trailer python -u render_v4.py \
  /work2/src/parth-gu-85.mp4 /work2/out/parth-alpha-85.mkv \
  /work2/relight/ext/kawaguchi2-plate.mp4 /work2/relight/nfull85.npz \
  /work2/relight/tfull85.npz /work2/relight/prof/kawaguchi85.json 0 1218 v4
