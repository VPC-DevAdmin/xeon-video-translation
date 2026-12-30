#!/usr/bin/env bash
set -eu
cd /data/scene-dec10/scenes/london-e5-v22
work=/work2/scenes/london-e5-v22
[[ -e cache ]] || ln -s ../london-e5-v21/cache cache
render() {
    docker run --rm --gpus "device=$2" -v /data/scene-dec10:/work2:ro -v "$PWD":$work -w $work \
      -e E5_RESTORE_SECONDS=15 -e PYTHONPATH=$work:$work/../london-e5-v21 -e OMP_NUM_THREADS=4 \
      wow-gen:trailer python trials.py "$1" >"$1.log" 2>&1 || { tail -20 "$1.log"; return 1; }
}
pids=()
while (($#)); do render "$1" "$2" & pids+=($!); shift 2; done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit "$status"
