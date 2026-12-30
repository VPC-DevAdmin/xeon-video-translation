#!/bin/bash
# Run after all five subtitle-free patch sets, restoration and the clean plate exist.
set -euo pipefail
test -s cache/audit.json && test -s skin.npy && test -s aligned.npy && test -s badge.npy
test -e plate.done
for i in {0..4}; do test -s "revised/edit$i.speech.npz"; done
devices=(0 1 2 5 6)
workers=()
: > segments.txt
for i in {0..4}; do
  first=$((i*250))
  last=$((first+250))
  if [ "$last" -gt 1218 ]; then last=1218; fi
  segment="segment-$first-$last.mkv"
  echo "file '$segment'" >> segments.txt
  if [ ! -s "$segment" ]; then
    bash run.sh "${devices[$i]}" full.py "$first" "$last" >"full-$first.log" 2>&1 &
    workers+=("$!")
  fi
done
result=0
for pid in "${workers[@]}"; do wait "$pid" || result=1; done
if [ "$result" -ne 0 ]; then tail -5 full-*.log; exit 1; fi
docker run --rm -v "$PWD":/out -w /out --entrypoint ffmpeg wow-gen:trailer \
 -v error -nostdin -y -f concat -safe 0 -i segments.txt -filter_threads 6 \
 -vf 'settb=1/600,setpts=24*N,fps=24,scale=out_color_matrix=bt709:out_range=tv,format=yuv420p' \
 -c:v libx264 -preset fast -tune grain -crf 13 -threads 24 \
 -colorspace bt709 -color_primaries bt709 -color_trc bt709 -movflags +faststart silent.partial.mp4
mv silent.partial.mp4 silent.mp4
sha256sum silent.mp4 |tee silent.sha256
