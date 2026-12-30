#!/usr/bin/env bash
# Longer paired trial, isolated from the five-second V20 caches and renders.
set -euo pipefail
cd /data/scene-dec10/scenes/london-e5-v21
work=/work2/scenes/london-e5-v21
for asset in seed models deps; do
    if [[ ! -e $asset ]]; then ln -s "../london-e5-v20/$asset" "$asset"; fi
done
run() {
    local gpu=$1
    shift
    docker run --rm --shm-size=20g --gpus "\"device=$gpu\"" \
        -v /data/scene-dec10:/work2:ro -v "$PWD":$work -w $work \
        -e E5_RESTORE_SECONDS=15 -e PYTHONPATH=$work/deps:$work \
        -e OMP_NUM_THREADS=4 wow-gen:trailer python "$@"
}
case "${1:-all}" in
    seed|all)
        run 1 crop.py
        run 1,2,4,5,6 seed/inference_cli.py track.mkv --dit_model seedvr2_ema_3b_fp16.safetensors \
            --model_dir models --resolution 832 --batch_size 49 --temporal_overlap 13 --cuda_device 0,1,2,3,4 \
            --uniform_batch_size --output_format png --output restored --seed 42 >seed.log 2>&1
        if [[ ${1:-} == seed ]]; then exit; fi ;;
    layers|render) ;;
    *) exit 2 ;;
esac
if [[ ${1:-} != render ]]; then run 1 restore.py; fi
run 1 render.py V20C >V20C.log 2>&1 &
control=$!
run 2 render.py V21 >V21.log 2>&1 &
trial=$!
status=0
for pid in "$control" "$trial"; do wait "$pid" || status=1; done
exit "$status"
