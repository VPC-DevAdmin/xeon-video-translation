#!/bin/bash
# Reuse the V17Mix presenter, calibration and matte on the XE7740.
set -eu
cd /data/scene-dec10/scenes/london-e5-v18
mkdir -p V18AB
test -s V18AB/plate.mp4
test -s original.mp4
ln -sfn ../london-e5-v16/sources sources
ln -sfn ../../london-e5-v13/london_e5_source/defocus.npy V18AB/defocus.npy
cp ../london-e5-v17/V17Mix/scene.json V18AB/scene.json
docker run --rm --name london-e5-v18-render --gpus device="${GPU:-1}" \
    -v /data/scene-dec10:/work2:ro -v "$PWD":/work2/scenes/london-e5-v18 \
    -w /work2/scenes/london-e5-v18 -e PYTHONPATH=/work2/scenes/london-e5-v17 \
    wow-gen:trailer python -m scene_render --root . --source original.mp4 render \
    --scene V18AB --start 437 --frames 375 --device cuda --out V18AB.mp4
