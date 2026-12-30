#!/bin/bash
set -eu
cd /data/scene-dec10/scenes/cities-motion-01
wait_for_action(){
    local name=$1 gpu=$2 take=$3
    for ((i=0;i<100;i++)); do
        if test -s "${take}1-a.mp4"; then
            bash finish.sh "$gpu" "$name" && echo "$name done"
            return
        fi
        sleep 5
    done
    echo "$name missing action"
    return 1
}
wait_for_action Budapest 5 danube &
a=$!
wait_for_action Prague 6 vltava &
b=$!
wait_for_action Trafalgar 7 square &
c=$!
wait "$a"; wait "$b"; wait "$c"
