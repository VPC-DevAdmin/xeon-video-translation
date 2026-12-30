#!/bin/bash
# Use the immutable 17Mix assets. Only its original plate and source inputs are read.
set -eu
key=${PWD##*/cities-motion-}
case "$key" in NearTram-B-wan18[A-D]|NearTram-B-wan18Mix|NearTram-B-wan18MixMotion|NearTram-B-wan18Control|NearTram-B-wan18Off) ;; *) exit 2 ;; esac
base=../cities-motion-NearTram-B-wan17Mix
mkdir -p Budapest
for a in "$base"/*; do
  name=${a##*/}
  case "$name" in Budapest|study-*.png|*.csv|*.log|*.scene.json|pipeline.json|trial.txt|motion_near.py|*.mp4) continue ;; esac
  if [[ ! -e $name ]]; then ln -s "$a" .; fi
done
for name in passC-a.mp4 exitD-a.mp4 pass{0,1,2,3}-a.mp4 danube{0,1}-a.mp4; do
  if [[ ! -e $name ]]; then ln -s "$base/$name" .; fi
done
for name in plate.mp4 defocus.npy; do
  if [[ ! -e Budapest/$name ]]; then ln -s "../$base/Budapest/$name" Budapest/; fi
done
echo "$key" >trial.txt
work=/work2/scenes/cities-motion-$key
docker run --rm --name "cities-motion-$key" --gpus "device=${1:-1}" -v /data/scene-dec10:/work2:ro -v "$PWD":$work -w $work \
    -e E5_RESTORE_SECONDS=15 -e PYTHONPATH=$work:$work/../seine-bridge-01:$work/../london-lounge-01:$work/../london-e5-v25:$work/../london-e5-v24:$work/../london-e5-v23:$work/../london-e5-v22:$work/../london-e5-v21 \
    -e OMP_NUM_THREADS=4 wow-gen:trailer python -u motion_near.py "$key"
if [[ $key == NearTram-B-wan18MixMotion ]]; then
  test -s Budapest.mp4
  sha256sum Budapest.mp4 >worker.sha256
  echo motion-ready
else
  echo stills-ready
fi
