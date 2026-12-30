#!/bin/bash
# usage: setup.sh NAME "pip args"
W=/data/accent-dec20/sota; N=$1; shift
docker run --rm --name sota-setup-$N -u $(id -u):$(id -g) -e HOME=$W/home -e HF_HOME=$W/hf -e HF_TOKEN=$(cat ~/.cache/huggingface/token) -e PIP_CACHE_DIR=$W/pipcache -v $W:$W -w $W pytorch/pytorch:2.7.1-cuda12.8-cudnn9-runtime bash -c "python -m venv --system-site-packages $W/venv-$N && $W/venv-$N/bin/pip install -q $* && echo PIP_OK" > $W/logs/setup-$N.log 2>&1
echo done > $W/logs/setup-$N.done
