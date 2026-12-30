#!/bin/bash
W=/data/accent-dec20/sota; R=$W/src/MOSS-TTS
docker run --rm --name sota-ft-train2 --gpus device=5 --shm-size 16g -e PYTHONPATH=$R:$W/ft/pylib -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -v xeon-video-translation_models:/models:ro -v $W:$W -w $R polyglot-demo/tts-moss:gpu bash -c "
true && \
python -m accelerate.commands.launch --num_processes 1 --mixed_precision bf16 moss_tts_delay/finetuning/sft.py --model-path /models/moss-tts-v1.5-oct8 --codec-path /models/moss-codec-oct8 --train-jsonl $W/ft/train_ok.jsonl --output-dir $W/ft/out2 --per-device-batch-size 1 --gradient-accumulation-steps 4 --learning-rate 5e-5 --warmup-ratio 0.05 --num-epochs 6 --mixed-precision bf16 --channelwise-loss-weight 1,32 --gradient-checkpointing" > $W/logs/ft_train2.log 2>&1
echo $? > $W/logs/ft_train2.done
