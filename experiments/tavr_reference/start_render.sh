#!/bin/sh
set -eu
for pair in 'seamus 0' 'chris 7'; do
 set -- $pair
 name=$1
 gpu=$2
 docker run -d --name "tavr-$name-oct12" --gpus "device=$gpu" --shm-size 8g \
  -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e PYTHONUNBUFFERED=1 \
  -e PYTHONPATH=/evaluation/experiment:/evaluation/source \
  -v /home/user/tavr-reference-oct12:/evaluation \
  -v xeon-video-translation_models:/models:ro \
  -v xeon-video-translation_tavr-oct12-models:/tavr-models:ro \
  --entrypoint sh polyglot-quality/tavr:oct12 -c \
  "while [ ! -f /tavr-models/verified-models.json ]; do sleep 10; done; exec python /evaluation/experiment/run.py --source /evaluation/source --sample /evaluation/samples/$name --models /tavr-models --output /evaluation/results/$name"
done
