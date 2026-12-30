#!/bin/bash
# Reuse the locked V7 perspective plate read-only, with a separate scene profile.
set -eu
cd /data/scene-dec10/scenes/cities-motion-08-mix
work=/work2/scenes/cities-motion-08-mix
for a in cache coverage.npy badge.npy aligned.npy sources skin.npy SeineF; do
    if [[ ! -L "$a" ]]; then ln -s "../seine-bridge-01/$a" .; fi
done
mkdir -p Budapest
for a in plate.mp4 defocus.npy; do
    if [[ ! -L "Budapest/$a" ]]; then ln -s "../../cities-motion-07-angle/Budapest/$a" Budapest/; fi
done
for a in C03b.png danube{0,1}{.json,-a.mp4}; do
    if [[ ! -L "$a" ]]; then ln -s "../cities-motion-01/$a" .; fi
done
echo V8Mix >trial.txt
docker run --rm --name "cities-08-mix" --gpus "device=${1:-5}" -v /data/scene-dec10:/work2:ro -v "$PWD":$work -w $work \
    -e E5_RESTORE_SECONDS=15 -e PYTHONPATH=$work:$work/../seine-bridge-01:$work/../london-lounge-01:$work/../london-e5-v25:$work/../london-e5-v24:$work/../london-e5-v23:$work/../london-e5-v22:$work/../london-e5-v21 \
    -e OMP_NUM_THREADS=4 wow-gen:trailer python -u motion_v8.py
