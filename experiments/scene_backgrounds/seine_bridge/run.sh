#!/usr/bin/env bash
set -eu
cd /data/scene-dec10/scenes/seine-bridge-01
work=/work2/scenes/seine-bridge-01
for asset in cache coverage.npy badge.npy aligned.npy; do
    [[ -e $asset ]] || ln -s ../london-e5-v25/$asset .
done
[[ -e sources ]] || ln -s ../london-e5-v19/sources .
log=$2-$1.log
docker run --rm --gpus "device=$1" -v /data/scene-dec10:/work2:ro -v "$PWD":$work -w $work \
  -e E5_RESTORE_SECONDS=15 -e PYTHONPATH=$work:$work/../london-lounge-01:$work/../london-e5-v25:$work/../london-e5-v24:$work/../london-e5-v23:$work/../london-e5-v22:$work/../london-e5-v21 \
  -e OMP_NUM_THREADS=4 wow-gen:trailer python "$2.py" "${@:3}" >"$log" 2>&1 || { tail -28 "$log"; exit 1; }
tail -4 "$log"
