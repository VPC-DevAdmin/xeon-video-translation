#!/bin/bash
set -eu
cd /data/scene-dec10
job=london-e5-v5-wan
run(){
 local gpu=$1; shift
 local args=()
 for k in "$@"; do args+=("$job/$k"); done
 docker run --rm --name "london-e5-v5-wan-$gpu" --gpus device=$gpu -e PYTHONPATH=/work/src/DiffSynth-Studio -v /data/wow-dec8:/work:ro -v /data/scene-dec10:/work2 -v /data/docker/volumes/xeon-video-translation_models/_data:/models:ro wow-gen:trailer python -u /work2/i2v3.py "${args[@]}" > "scenes/$job/gpu$gpu.log" 2>&1
}
run 0 land1 & run 1 land2 & run 2 hop1 & run 4 hop2 & run 5 peck1 & run 6 peck2 & run 7 rest &
wait
cd scenes/$job
for k in *.json; do test -s "${k%.json}-a.mp4" || exit 1; done
echo DONE
