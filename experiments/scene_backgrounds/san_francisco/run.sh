#!/usr/bin/env bash
# Run on XE7740 from a sibling of the established Seine F working directory.
set -eu
cd /data/scene-dec10/scenes/san-francisco-01
work=/work2/scenes/san-francisco-01
for asset in cache coverage.npy badge.npy aligned.npy skin.npy sources; do
    [[ -e $asset ]] || ln -s ../seine-bridge-01/$asset .
done
docker run --rm --gpus "device=$1" -v /data/scene-dec10:/work2:ro -v "$PWD":$work -w $work \
  -e E5_RESTORE_SECONDS=15 -e PYTHONPATH=$work:$work/../seine-bridge-01:$work/../london-lounge-01:$work/../london-e5-v25:$work/../london-e5-v24:$work/../london-e5-v23:$work/../london-e5-v22:$work/../london-e5-v21 \
  -e OMP_NUM_THREADS=4 wow-gen:trailer python -u sf_stills.py "$2"
