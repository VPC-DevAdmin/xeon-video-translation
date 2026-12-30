#!/bin/bash
set -eu
cd /data/scene-dec10/scenes/cities-motion-01
job=cities-motion-01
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
run 1 danube0 danube1 & pids+=($!)
run 2 vltava0 vltava1 & pids+=($!)
run 4 square0 square1 & pids+=($!)
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
echo "$status" > generation.status
exit "$status"
