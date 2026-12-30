#!/bin/bash
set -eu
cd /data/scene-dec10/scenes/cities-motion-04
work=/work2/scenes/cities-motion-04
for a in cache coverage.npy badge.npy aligned.npy sources skin.npy; do
    if ! test -e "$a"; then ln -sT "../seine-bridge-01/$a" "$a" || test "$a" -ef "../seine-bridge-01/$a"; fi
done
run(){
    local gpu=$1 city=$2
    shift 2
    docker run --rm --name "cities-04-$city" --gpus "device=$gpu" -v /data/scene-dec10:/work2:ro -v "$PWD":$work -w $work \
        -e E5_RESTORE_SECONDS=15 -e PYTHONPATH=$work:$work/../seine-bridge-01:$work/../london-lounge-01:$work/../london-e5-v25:$work/../london-e5-v24:$work/../london-e5-v23:$work/../london-e5-v22:$work/../london-e5-v21 \
        -e OMP_NUM_THREADS=4 wow-gen:trailer bash -ec "$*" >"$city.log" 2>&1 || { tail -28 "$city.log"; return 1; }
}
if [[ $1 == check ]]; then
    run 5 check 'python -c "import film;print(film.SOURCE,film.COUNT)" && python fourth.py --proof Prague Budapest Trafalgar'
else
    gpu=$1
    city=$2
    if [[ ${3:-} == presenter ]]; then
        run "$gpu" "$city" "python -u film.py $city && echo complete"
    else
        run "$gpu" "$city" "python -u fourth.py $city && echo plate-ready && python -u film.py $city && echo complete"
    fi
fi
