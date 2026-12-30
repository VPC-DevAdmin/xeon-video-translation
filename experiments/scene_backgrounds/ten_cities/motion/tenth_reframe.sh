#!/bin/bash
# Isolate the still review from all existing motion runs.
set -eu
cd /data/scene-dec10/scenes/cities-motion-10e2
work=/work2/scenes/cities-motion-10e2
for a in cache coverage.npy badge.npy aligned.npy sources skin.npy SeineF; do
    if [[ ! -L "$a" ]]; then ln -s "../seine-bridge-01/$a" .; fi
done
for a in Budapest Budapest.scene.json Korzo.png C03b.png danube{0,1}{.json,-a.mp4}; do
    if [[ ! -L "$a" ]]; then ln -s "../cities-motion-09b/$a" .; fi
done
docker run --rm --name "cities-10e2-stills" --gpus "device=${1:-5}" -v /data/scene-dec10:/work2:ro -v "$PWD":$work -w $work \
    -e E5_RESTORE_SECONDS=15 -e PYTHONPATH=$work:$work/../seine-bridge-01:$work/../london-lounge-01:$work/../london-e5-v25:$work/../london-e5-v24:$work/../london-e5-v23:$work/../london-e5-v22:$work/../london-e5-v21 \
    -e OMP_NUM_THREADS=4 wow-gen:trailer python -u budapest_v10.py --reframe
