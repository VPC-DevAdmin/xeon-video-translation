set -eu
export E5_RESTORE_SECONDS=15
D=/work2/scenes/budapest-hu26b
for f in seed deps models; do test -e $f || ln -s ../london-e5-v21/$f .; done
test -e scene_render || ln -s ../london-e5-v23/scene_render .
run() {
 docker run --rm --gpus device=4 -v /data/scene-dec10:/work2:ro -v "$PWD":$D -w $D -e E5_RESTORE_SECONDS=15 -e PYTHONPATH=$D:$D/deps:$D/../london-e5-v21 -e OMP_NUM_THREADS=4 wow-gen:trailer python -u "$@"
}
if [ ! -e track.json ]; then run crop.py; fi
if [ ! -e seed.done ]; then
run seed/inference_cli.py track.mkv --dit_model seedvr2_ema_3b_fp16.safetensors --model_dir models --resolution 832 --batch_size 49 --temporal_overlap 13 --uniform_batch_size --output_format png --output restored --seed 42 >seed.log 2>&1
touch seed.done
fi
run restore.py
run cheek.py
run seine_skin.py
