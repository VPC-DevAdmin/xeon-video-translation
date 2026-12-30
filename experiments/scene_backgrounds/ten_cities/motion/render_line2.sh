#!/bin/bash
# Run once in cities-motion-NearTram-B-wan01 alongside unmodified parent jobs.
set -eu
case "${PWD##*/}" in
    cities-motion-NearTram-B-wan01|cities-motion-NearTram-B-wan02|cities-motion-NearTram-B-wan03|cities-motion-NearTram-B-wan04[ABCD]|cities-motion-NearTram-B-wan05[BCDEFG]|cities-motion-NearTram-B-wan05Mix|cities-motion-NearTram-B-wan06[ABC]|cities-motion-NearTram-B-wan06Mix|cities-motion-NearTram-B-wan07[ABCD]|cities-motion-NearTram-B-wan07Mix|cities-motion-NearTram-B-wan08[ABC]|cities-motion-NearTram-B-wan08Mix|cities-motion-NearTram-B-wan08A2|cities-motion-NearTram-B-wan08Mix2|cities-motion-NearTram-B-wan09[ABC]|cities-motion-NearTram-B-wan09Mix|cities-motion-NearTram-B-wan10[ABCD]|cities-motion-NearTram-B-wan10Mix|cities-motion-NearTram-B-wan11[ABCDT]|cities-motion-NearTram-B-wan11Mix|cities-motion-NearTram-B-wan12[ABCDE]|cities-motion-NearTram-B-wan12Mix|cities-motion-NearTram-B-wan13[ABCDE]|cities-motion-NearTram-B-wan13Mix) key=${PWD##*/cities-motion-} ;;
    *) exit 2 ;;
esac
src=../line2-departure-01
if [[ $key == NearTram-B-wan03 || $key == NearTram-B-wan04[ABCD] || $key == NearTram-B-wan05* || $key == NearTram-B-wan0[6789]* || $key == NearTram-B-wan1[0123]* ]]; then src=../line2-departure-03; fi
for f in "$src"/*-a.mp4 "$src"/*.json "$src"/*.png "$src"/generate_line2.sh; do
  if [[ ! -e "${f##*/}" ]]; then ln -s "$f" .; fi
done
if [[ ! -e wan_runner.py ]]; then ln -s "$src"/runner.py wan_runner.py; fi
bash motion_near.sh "$key" "${1:-1}"
