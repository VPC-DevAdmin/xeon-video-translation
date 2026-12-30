#!/bin/bash
set -eu
src=../../../gujarati-dec18/parth-gujarati-native-accent-v2.mp4
test "$(shasum -a 256 "$src" | cut -d' ' -f1)" = 7512891b5f7283f1a435676be470f2bb20efb84cebc88f3c0cb03e35debb9647
ffmpeg -v error -y -ss 17.48 -i "$src" -t 15 -vf 'scale=1632:918:flags=lanczos,crop=1406:918:0:0,pad=1920:1080:514:162' -c:v libx264 -crf 12 -c:a aac -b:a 192k v5/job/new85.mp4
cp r4/half/job/{passes,variants}.py v5/job/
sed 's/562/437/g;s/687/812/g;s/0, 125, 0/0, 375, 0/;s/in .CH.}/in "H"}/;s/V4 A-D/V5 H/;s/"14", "-preset"/"17", "-preset"/' r4/half/job/render.py > v5/job/render.py
sed 's/0 125/0 375/' r4/half/job/run.sh > v5/job/run.sh
