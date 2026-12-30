#!/bin/bash
set -eu
cd /data/scene-dec10/scenes/cities-motion-06
gpu=$1
trial=$2
entry=sixth.py
case "$trial" in
    A|B|C|D|D2|D3|D4|D5) city=Budapest ;;
    D6) city=Budapest; entry=danube.py ;;
    P) city=Prague ;;
    T) city=Trafalgar; entry=trafalgar_v6.py ;;
    *) exit 2 ;;
esac
mkdir -p "$trial"
cp cities.py revision.py third.py fourth.py fifth.py sixth.py study.py film.py compare.py runner.py "$trial/"
if [[ $trial == D6 ]]; then cp danube.py "$trial/"; fi
if [[ $trial == T ]]; then
    cp TrafalgarStone.png C07b.png bowl.png bowl{0,1,2,3}{.json,-a.mp4} fountain.py trafalgar_v6.py "$trial/"
fi
cd "$trial"
echo "$trial" >trial.txt
# Mount each trial at the same depth as the other working directories.
for a in cache coverage.npy badge.npy aligned.npy sources skin.npy; do
    if [[ ! -e "$a" && ! -L "$a" ]]; then ln -s "../seine-bridge-01/$a" .; fi
done
for path in ../../cities-motion-01/{danube,vltava}{0,1}{.json,-a.mp4} ../../cities-motion-01/{C02,C03b}.png; do
    asset=${path##*/}
    if [[ ! -L "$asset" ]]; then ln -s "../cities-motion-01/$asset" .; fi
done
work=/work2/scenes/cities-motion-06
docker run --rm --name "cities-06-$trial" --gpus "device=$gpu" -v /data/scene-dec10:/work2:ro -v "$PWD":$work -w $work \
    -e E5_RESTORE_SECONDS=15 -e PYTHONPATH=$work:$work/../seine-bridge-01:$work/../london-lounge-01:$work/../london-e5-v25:$work/../london-e5-v24:$work/../london-e5-v23:$work/../london-e5-v22:$work/../london-e5-v21 \
    -e OMP_NUM_THREADS=4 wow-gen:trailer bash -ec "python -u $entry $city && echo plate-ready && python -u film.py $city && echo complete" > "$city.log" 2>&1
