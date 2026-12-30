#!/bin/bash
set -eu
cd /data/scene-dec10/scenes/london-e5-v19
python3 profiles.py
render() {
    local name=$1 gpu=$2
    docker run --rm --name "london-$name" --gpus device="$gpu" \
        -v /data/scene-dec10:/work2:ro -v "$PWD":/work2/scenes/london-e5-v19 \
        -w /work2/scenes/london-e5-v19 -e PYTHONPATH=/work2/scenes/london-e5-v19 \
        wow-gen:trailer python -m scene_render --root . --source ../london-e5-v18/original.mp4 \
        render --scene "$name" --start 437 --frames 375 --device cuda --out "$name.mp4" >"$name.log" 2>&1 || { tail -25 "$name.log"; return 1; }
}
if (($#)); then render "$@"; exit; fi
pids=()
render V19A 1 & pids+=($!)
render V19B 2 & pids+=($!)
render V19C 4 & pids+=($!)
render V19Mix 5 & pids+=($!)
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit "$status"
