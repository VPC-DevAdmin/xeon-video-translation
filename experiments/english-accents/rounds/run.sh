#!/bin/bash
# usage: run.sh VENV GPU SCRIPT [image-suffix]
W=/data/accent-dec20/sota; N=$1; G=$2; S=$3; IMG=${4:-runtime}
docker run --rm --name sota-run-$N-$$ --gpus "device=$G" -u $(id -u):$(id -g) -e HOME=$W/home -e HF_HOME=$W/hf -e HF_TOKEN=$(cat ~/.cache/huggingface/token) -v $W:$W -w $W pytorch/pytorch:2.7.1-cuda12.8-cudnn9-$IMG $W/venv-$N/bin/python $S > $W/logs/run-$(basename $S .py).log 2>&1
echo $? > $W/logs/run-$(basename $S .py).done
