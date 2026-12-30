#!/bin/bash
set -eu
cd /data/scene-dec10/scenes/london-e5-v8
run() {
    local gpu=$1 version=$2 plate=$3
    docker run --rm --gpus device="$gpu" -v /data/scene-dec10:/work2:ro -v "$PWD:/run-e5" -w /run-e5 \
      -e DISPLAY_PLATE="$plate.mp4" -e VERSION="$version" -e V3_CONTROL=new85.mp4 -e OMP_NUM_THREADS=4 \
      wow-gen:trailer python -u render.py new85.mp4 /work2/out/parth-alpha-85.mkv V7b.mp4 \
      /work2/relight/nfull85.npz /work2/relight/tfull85.npz /work2/relight/prof/kawaguchi85.json 0 750 "London-E5-$version" > "$version.log" 2>&1
}
run 1 V7b V7b & a=$!
run 2 V8A V8A & b=$!
run 4 V8B V8B & c=$!
run 5 V8C V8B & d=$!
wait "$a"; wait "$b"; wait "$c"; wait "$d"
