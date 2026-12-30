#!/bin/bash
W=/data/accent-dec20/sota; cd $W; D="-u $(id -u):$(id -g) -e HOME=$W/home -e HF_HOME=$W/hf -e NUMBA_CACHE_DIR=/tmp/numba -e MPLCONFIGDIR=/tmp/mpl -v $W:$W"
while [ ! -f logs/r3_moss.done ]; do sleep 5; done
( docker run --rm --name sota-r3-seed --gpus device=1 $D -e PATH=$W/venv-seedvc/bin:/opt/conda/bin:/usr/bin:/bin pytorch/pytorch:2.7.1-cuda12.8-cudnn9-devel bash -c "$W/venv-seedvc/bin/python $W/r3_rv_seed.py; $W/venv-seedvc/bin/pip install -q inflect unidecode eng_to_ipa pypinyin jieba cn2an; $W/venv-seedvc/bin/python $W/r3_rv_ov.py" > logs/r3_seed_ov.log 2>&1 ) &
( docker run --rm --name sota-r3-cbvc --gpus device=5 $D pytorch/pytorch:2.7.1-cuda12.8-cudnn9-runtime $W/venv-chatterbox/bin/python $W/r3_rv_cbvc.py > logs/r3_cbvc.log 2>&1 ) &
docker run --rm --name sota-r3-cosy --gpus device=2 $D -v xeon-video-translation_models:/models:ro -w /opt/CosyVoice polyglot-demo/tts-cosyvoice:gpu python $W/r3_rv_cosy.py > logs/r3_cosy.log 2>&1
wait; echo done > logs/r3.done
