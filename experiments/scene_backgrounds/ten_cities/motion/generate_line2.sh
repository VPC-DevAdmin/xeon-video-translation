#!/bin/bash
set -eu
job=line2-departure-01
cd /data/scene-dec10/scenes/$job
run_take() {
    local gpu="$1" action="$2"
    docker run --rm --name "$job-$action" --gpus "device=$gpu" \
       -e PYTHONPATH=/work/src/DiffSynth-Studio -v /data/wow-dec8:/work:ro \
       -v "$PWD:/work2/scenes/$job" -v /data/docker/volumes/xeon-video-translation_models/_data:/models:ro \
       wow-gen:trailer python -u /work2/scenes/$job/runner.py "$job/$action" > "$action.log" 2>&1
}
if (($#)); then run_take "$@"; exit; fi
pids=()
for spec in "1 passA" "2 passB" "4 passC" "5 exitA" "7 exitB" "0 long"; do
    run_take ${spec} & pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
echo "$status" > generation.status
exit "$status"
