#!/usr/bin/env bash
# Run in a fresh V5 run directory on XE7740.
set -euo pipefail
root=${SCENE_ROOT:-/data/scene-dec10}
base="$root/scenes/kawa-c85-v4"
patch -s -o render_v5.py "$base/render_v4.py" < "${PATCH_FILE:-v4.patch}"
docker run --rm --gpus "device=${GPU:-1}" -v "$root:/work2:ro" -v "$PWD:/run-v5" \
  -w /run-v5 -e PYTHONPATH=/work2/scenes/kawa-c85-v4 \
  -e DISPLAY_PLATE=/work2/scenes/kawa-c85-r21/scene21.mp4 \
  -e V4_CONTROL=/work2/scenes/kawa-c85-v4/v4-C.mp4 \
  -e OMP_NUM_THREADS=4 wow-gen:trailer python -u render_v5.py \
  /work2/src/parth-gu-85.mp4 /work2/out/parth-alpha-85.mkv \
  /work2/relight/ext/kawaguchi2-plate.mp4 /work2/relight/nfull85.npz \
  /work2/relight/tfull85.npz /work2/relight/prof/kawaguchi85.json 0 1218 v5
