#!/bin/bash
export PATH=/data/accent-dec20/sota/venv-seedvc/bin:$PATH; W=/data/accent-dec20/sota; cd $W/src/seed-vc
for ref in hurston-male p310; do for i in 1 2 3 4 5 6; do
  mkdir -p $W/out/seedvc2/$ref-L$i
  $W/venv-seedvc/bin/python inference_v2.py --source $W/in/src-L$i.wav --target $W/refs/$ref.wav --output $W/out/seedvc2/$ref-L$i --diffusion-steps 30 --convert-style true || echo FAIL $ref $i
done; done
