set -eu
D=/work2/scenes/budapest60
A=$D/../cities-motion-NearTram-B-wan26B
docker run --rm --gpus device=1 -v /data/scene-dec10:/work2:ro -v "$PWD":$D -w "$D" \
 -e PYTHONPATH=$D:$A:$A/../seine-bridge-01:$A/../london-lounge-01:$A/../london-e5-v25:$A/../london-e5-v24:$A/../london-e5-v23:$A/../london-e5-v22:$A/../london-e5-v21 \
 -e E5_RESTORE_SECONDS=15 -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=4 \
 wow-gen:trailer python -u "$@"
