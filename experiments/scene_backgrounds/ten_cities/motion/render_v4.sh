#!/bin/bash
set -eu
cd /data/scene-dec10/scenes/cities-motion-04
for asset in ../cities-motion-01/{danube,vltava,square}{0,1}{-a.mp4,.json} ../cities-motion-01/{C03b,C02,C07b}.png ../cities-motion-01/{runner,compare}.py; do
    test -s "$asset" || exit 1
    if [[ ! -e "${asset##*/}" ]]; then ln -s "$asset" .; fi
done
bash fourth.sh 5 Budapest & a=$!
bash fourth.sh 6 Prague & b=$!
bash fourth.sh 7 Trafalgar & c=$!
ok=0
for pid in "$a" "$b" "$c"; do wait "$pid" || ok=1; done
echo "$ok" > render.status
exit "$ok"
