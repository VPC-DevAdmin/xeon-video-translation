#!/bin/bash
# Run in a separate directory per treatment alongside the read-only V11 still inputs.
set -eu
case "$1" in NearTram-[ABC]-wire|NearTram-[ABC]-wire-off|NearTram-Empty-wire|NearTram-B-wan01|NearTram-B-wan02|NearTram-B-wan03|NearTram-B-wan04[ABCD]|NearTram-B-wan05[BCDEFG]|NearTram-B-wan05Mix|NearTram-B-wan06[ABC]|NearTram-B-wan06Mix|NearTram-B-wan07[ABCD]|NearTram-B-wan07Mix|NearTram-B-wan08[ABC]|NearTram-B-wan08Mix|NearTram-B-wan08A2|NearTram-B-wan08Mix2|NearTram-B-wan09[ABC]|NearTram-B-wan09Mix|NearTram-B-wan10[ABCD]|NearTram-B-wan10Mix|NearTram-B-wan11[ABCDT]|NearTram-B-wan11Mix|NearTram-B-wan12[ABCDE]|NearTram-B-wan12Mix|NearTram-B-wan13[ABCDE]|NearTram-B-wan13Mix) ;; *) exit 2 ;; esac
cd /data/scene-dec10/scenes/cities-motion-${1#V}
work=/work2/scenes/cities-motion-${1#V}
src=../cities-motion-20Empty
if [[ $1 == NearTram-B-wan04B ]]; then src=../cities-motion-20Tram; fi
cp "$src"/*.py .
for a in motion_v20.sh motion_v19.sh generate_v18.sh pass{0,1,2,3}{.json,-start.png,-end.png,-a.mp4} cache coverage.npy badge.npy aligned.npy sources skin.npy SeineF Korzo.png C03b.png danube{0,1}{.json,-a.mp4}; do
    if [[ ! -L "$a" ]]; then ln -s "$src/$a" .; fi
done
mkdir -p Budapest
if [[ $1 == NearTram-B-wan05[EFG] || $1 == NearTram-B-wan05Mix || $1 == NearTram-B-wan0[6789]* || $1 == NearTram-B-wan1[0123]* ]]; then
  # Never render through a symlink to an approved plate.
  test ! -L Budapest/plate.mp4 && test ! -L Budapest/defocus.npy || exit 3
else
for a in defocus.npy plate.mp4; do
  if [[ ! -L Budapest/$a ]]; then ln -s ../$src/Budapest/$a Budapest/$a; fi
done
fi
echo "$1" >trial.txt
docker run --rm --name "cities-motion-$1" --gpus "device=${2:-5}" -v /data/scene-dec10:/work2:ro -v "$PWD":$work -w $work \
    -e E5_RESTORE_SECONDS=15 -e PYTHONPATH=$work:$work/../seine-bridge-01:$work/../london-lounge-01:$work/../london-e5-v25:$work/../london-e5-v24:$work/../london-e5-v23:$work/../london-e5-v22:$work/../london-e5-v21 \
    -e OMP_NUM_THREADS=4 wow-gen:trailer python -u motion_near.py "$1"
