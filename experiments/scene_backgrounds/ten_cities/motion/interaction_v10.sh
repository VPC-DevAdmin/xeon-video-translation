#!/bin/bash
set -eu
cd /data/scene-dec10/scenes/cities-motion-10mix-e2-light
work=/work2/scenes/cities-motion-10mix-e2-light
for a in cache coverage.npy badge.npy aligned.npy sources skin.npy SeineF; do
    if [[ ! -L "$a" ]]; then ln -s "../seine-bridge-01/$a" .; fi
done
for a in Korzo.png C03b.png danube{0,1}{.json,-a.mp4}; do
    if [[ ! -L "$a" ]]; then ln -s "../cities-motion-09b/$a" .; fi
done
mkdir -p Budapest
for a in plate.mp4 defocus.npy; do
    if [[ ! -L "Budapest/$a" ]]; then ln -s "../../cities-motion-10mix-e2/Budapest/$a" "Budapest/$a"; fi
done
echo V10Mix-E2-Light >trial.txt
docker run --rm --name "cities-10mix-e2-light" --gpus "device=${1:-5}" -v /data/scene-dec10:/work2:ro -v "$PWD":$work -w $work \
    -e E5_RESTORE_SECONDS=15 -e PYTHONPATH=$work:$work/../seine-bridge-01:$work/../london-lounge-01:$work/../london-e5-v25:$work/../london-e5-v24:$work/../london-e5-v23:$work/../london-e5-v22:$work/../london-e5-v21 \
    -e OMP_NUM_THREADS=4 wow-gen:trailer python -u interaction_v10.py
