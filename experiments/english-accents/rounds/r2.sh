#!/bin/bash
W=/data/accent-dec20/sota; cd $W
( ./run.sh chatterbox 5 r2_chatterbox.py ) &
docker run --rm --name sota-r2-moss --gpus device=2 -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -v /home/user/xeon-video-translation/services/tts-moss/app:/app/app:ro -v xeon-video-translation_models:/models:ro -v $W:$W -w /app polyglot-demo/tts-moss:gpu python $W/r2_moss.py > logs/r2_moss.log 2>&1
wait
docker run --rm --name sota-r2-revoice --gpus device=1 -u $(id -u):$(id -g) -e HOME=$W/home -e HF_HOME=$W/hf -e PATH=$W/venv-seedvc/bin:/opt/conda/bin:/usr/bin:/bin -v $W:$W pytorch/pytorch:2.7.1-cuda12.8-cudnn9-devel $W/venv-seedvc/bin/python $W/r2_revoice.py > logs/r2_revoice.log 2>&1
echo done > logs/r2.done
