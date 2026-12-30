#!/bin/bash
W=/data/accent-dec20/sota; cd $W; export PATH=$W/venv-seedvc/bin:$PATH
while [ ! -f logs/run-gen_moss.done ]; do sleep 5; done
docker run --rm -u $(id -u):$(id -g) -v $W:$W pytorch/pytorch:2.7.1-cuda12.8-cudnn9-runtime $W/venv-hurston/bin/python $W/collect.py > logs/collect.log 2>&1
( docker run --rm --name sota-revoice-seed --gpus device=1 -u $(id -u):$(id -g) -e HOME=$W/home -e HF_HOME=$W/hf -e PATH=$W/venv-seedvc/bin:/opt/conda/bin:/usr/bin:/bin -v $W:$W pytorch/pytorch:2.7.1-cuda12.8-cudnn9-devel $W/venv-seedvc/bin/python $W/revoice_seed.py > logs/revoice_seed.log 2>&1 ) &
docker run --rm --name sota-revoice-cosy --gpus device=2 -u $(id -u):$(id -g) -v xeon-video-translation_models:/models:ro -v $W:$W -w /opt/CosyVoice polyglot-demo/tts-cosyvoice:gpu python $W/revoice_cosy.py > logs/revoice_cosy.log 2>&1
wait; echo done > logs/post.done
