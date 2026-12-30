#!/bin/bash
# Run in a separate directory per treatment alongside the read-only V11 still inputs.
set -eu
case "$1" in V20Empty|V20Tram) ;; *) exit 2 ;; esac
cd /data/scene-dec10/scenes/cities-motion-${1#V}
work=/work2/scenes/cities-motion-${1#V}
src=../cities-motion-19Mix
cp "$src"/*.py .
for a in motion_v19.sh generate_v18.sh pass{0,1,2,3}{.json,-start.png,-end.png,-a.mp4} cache coverage.npy badge.npy aligned.npy sources skin.npy SeineF Korzo.png C03b.png danube{0,1}{.json,-a.mp4}; do
    if [[ ! -L "$a" ]]; then ln -s "$src/$a" .; fi
done
echo "$1" >trial.txt
docker run --rm --name "cities-motion-$1" --gpus "device=${2:-5}" -v /data/scene-dec10:/work2:ro -v "$PWD":$work -w $work \
    -e E5_RESTORE_SECONDS=15 -e PYTHONPATH=$work:$work/../seine-bridge-01:$work/../london-lounge-01:$work/../london-e5-v25:$work/../london-e5-v24:$work/../london-e5-v23:$work/../london-e5-v22:$work/../london-e5-v21 \
    -e OMP_NUM_THREADS=4 wow-gen:trailer python -u motion_v20.py "$1"
