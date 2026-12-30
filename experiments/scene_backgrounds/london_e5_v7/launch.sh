#!/bin/bash
set -eu
cd /data/scene-dec10
job=london-e5-v7
run(){
 local gpu=$1; shift
 local args=()
 for k in "$@"; do args+=("$job/$k"); done
 docker run --rm --name "london-e5-v7-$gpu" --gpus device=$gpu -e PYTHONPATH=/work/src/DiffSynth-Studio -v /data/wow-dec8:/work:ro -v /data/scene-dec10:/work2 -v /data/docker/volumes/xeon-video-translation_models/_data:/models:ro wow-gen:trailer python -u /work2/i2v3.py "${args[@]}" > "scenes/$job/gpu$gpu.log" 2>&1
}
run 0 p0 & run 1 p1 & run 2 p2 & run 4 p3 & run 5 p4 & run 6 p5 & run 7 p6 &
wait
cd scenes/$job
for k in *.json; do test -s "${k%.json}-a.mp4" || exit 1; done
echo DONE
