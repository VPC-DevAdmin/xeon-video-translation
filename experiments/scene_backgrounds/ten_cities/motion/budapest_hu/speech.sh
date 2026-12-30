set -eu
docker run --rm --gpus "device=${2:-2}" -v /data/scene-dec10:/work2:ro -v "$PWD":/out -v xeon-video-translation_models:/models:ro -e TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 -e OMP_NUM_THREADS=4 -w /out --entrypoint python polyglot-demo/backend:gpu -u "$1"
