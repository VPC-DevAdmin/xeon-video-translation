#!/bin/bash
set -eu
cd /data/scene-dec10/scenes/london-e5-v18
job=london-e5-v18
run() {
    local gpu=$1
    shift
    local args=()
    for k in "$@"; do args+=("$job/$k"); done
    docker run --rm --name "$job-$gpu" --gpus device="$gpu" \
        -e PYTHONPATH=/work/src/DiffSynth-Studio -v /data/wow-dec8:/work:ro \
        -v /data/scene-dec10:/work2 -v /data/docker/volumes/xeon-video-translation_models/_data:/models:ro \
        wow-gen:trailer python -u /work2/scenes/$job/runner.py "${args[@]}" > "gpu$gpu.log" 2>&1
}
if (($#)); then run "$@"; exit; fi
pids=()
run 1 fly0 feed0 & pids+=($!)
run 2 fly1 feed1 & pids+=($!)
run 4 fly2 feed2 & pids+=($!)
run 5 fly3 feed3 & pids+=($!)
run 0 walk0 look0 & pids+=($!)
run 6 walk1 & pids+=($!)
run 7 look1 fly4 & pids+=($!)
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit "$status"
