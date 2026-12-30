#!/bin/bash
# Use the immutable 16A assets. Only its original plate and source inputs are read.
set -eu
key=${PWD##*/cities-motion-}
case "$key" in NearTram-B-wan17[A-F]|NearTram-B-wan17Mix) ;; *) exit 2 ;; esac
base=../cities-motion-NearTram-B-wan16A
mkdir -p Budapest
for a in "$base"/*; do
  name=${a##*/}
  case "$name" in Budapest|*.csv|*.log|*.scene.json|pipeline.json|trial.txt|motion_near.py|*.mp4) continue ;; esac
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
# Decode consecutive frames, retaining the shutter samples used by the photo study.
docker run --rm -v "$PWD":/out -w /out wow-gen:trailer python -c '
import cv2 as cv
c = cv.VideoCapture("Budapest.mp4")
assert c.get(cv.CAP_PROP_FPS) == 24 and c.get(cv.CAP_PROP_FRAME_COUNT) == 360
for n in range(301):
    ok, frame = c.read()
    assert ok and frame.shape == (1080,1920,3)
    if n in (36,192,300):
        assert cv.imwrite(f"study-{n}.png", frame)
print("stills-ready")
'
