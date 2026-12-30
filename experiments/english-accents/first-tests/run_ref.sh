#!/bin/bash
cd /tmp/accent-exp; rm -f ref.done
U=https://datashare.ed.ac.uk/server/api/core/bitstreams/535f4286-e54c-4038-838c-a02285e32cb2/content
pats=""; for s in p237 p245; do for n in 003 004 005; do pats="$pats wav48_silence_trimmed/$s/${s}_${n}_mic1.flac txt/$s/${s}_${n}.txt"; done; done
M="-v xeon-video-translation_jobs:/jobs -v xeon-video-translation_models:/models:ro -v /tmp/accent-exp:/w"
docker run --rm --name accent-refcosy-dec19 --gpus device=3 $M -w /opt/CosyVoice polyglot-demo/tts-cosyvoice:gpu python /w/ref_cosy.py > refcosy.log 2>&1
docker run --rm --name accent-refmoss-dec19 --gpus device=3 -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -v /home/user/xeon-video-translation/services/tts-moss/app:/app/app:ro $M -w /app polyglot-demo/tts-moss:gpu python /w/ref_moss.py > refmoss.log 2>&1
docker run --rm --name accent-refvc-dec19 --gpus device=3 $M -w /opt/CosyVoice polyglot-demo/tts-cosyvoice:gpu python /w/ref_vc.py > refvc.log 2>&1
echo done > ref.done
