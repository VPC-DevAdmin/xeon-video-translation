#!/bin/bash
set -eu
variant=mix70
trial=V7Mix70
args=()
if [[ "${2:-}" == "--perspective" ]]; then
    variant=angle
    trial=V7Mix70Angle
    args=(--perspective)
fi
cd "/data/scene-dec10/scenes/cities-motion-07-$variant"
work="/work2/scenes/cities-motion-07-$variant"
for a in cache coverage.npy badge.npy aligned.npy sources skin.npy; do
    if [[ ! -L "$a" ]]; then ln -s "../seine-bridge-01/$a" .; fi
done
for a in C03b.png danube{0,1}{.json,-a.mp4}; do
    if [[ ! -L "$a" ]]; then ln -s "../cities-motion-01/$a" .; fi
done
echo "$trial" >trial.txt
docker run --rm --name "cities-07-$variant" --gpus "device=${1:-5}" -v /data/scene-dec10:/work2:ro -v "$PWD":$work -w $work \
    -e E5_RESTORE_SECONDS=15 -e PYTHONPATH=$work:$work/../seine-bridge-01:$work/../london-lounge-01:$work/../london-e5-v25:$work/../london-e5-v24:$work/../london-e5-v23:$work/../london-e5-v22:$work/../london-e5-v21 \
    -e OMP_NUM_THREADS=4 wow-gen:trailer python -u motion_v7.py "${args[@]}"
