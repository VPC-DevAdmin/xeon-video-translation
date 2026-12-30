#!/usr/bin/env bash
# On XE7740, from the v20 experiment directory. Check available GPU slots first.
set -euo pipefail
cd /data/scene-dec10/scenes/london-e5-v20
work=/work2/scenes/london-e5-v20
run() {
    local gpu=$1
    shift
    docker run --rm --gpus device="$gpu" -v /data/scene-dec10:/work2:ro \
        -v "$PWD":$work -w $work -e PYTHONPATH=$work/deps:$work wow-gen:trailer python "$@"
}
case "${1:-all}" in
    prepare|all)
        run 1 crop.py
        run 2 seed/inference_cli.py track.mkv --dit_model seedvr2_ema_3b_fp16.safetensors \
            --model_dir models --resolution 832 --batch_size 49 --temporal_overlap 13 \
            --uniform_batch_size --output_format png --output restored --seed 42 >seed.log 2>&1
        run 1 restore.py
        if [[ ${1:-} == prepare ]]; then exit; fi ;;
    layers) run 1 restore.py; exit ;;
    render) ;;
    *) run "$2" render.py "$1"; exit ;;
esac
labels=(V19Mix V20A V20B V20C V20D V20E)
gpus=(1 2 4 5 6 7)
pids=()
for i in "${!labels[@]}"; do
    name=${labels[$i]}
    run "${gpus[$i]}" render.py "$name" >"$name.log" 2>&1 &
    pids+=($!)
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit "$status"
