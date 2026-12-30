#!/bin/bash
set -eu
clip=v5/London-E5-V5.mp4
ffprobe -v error -show_entries stream=codec_name,width,height,r_frame_rate,duration,nb_frames "$clip"
for f in v5/job/new85.mp4 "$clip"; do ffmpeg -v error -i "$f" -map 0:a -c copy -f hash -;done
ffmpeg -v error -y -i "$clip" -vf 'crop=960:720:0:302,scale=1440:1080:flags=lanczos' -an -pix_fmt yuv420p -c:v libx264 -crf 14 -movflags +faststart v5/pigeons.mp4
ffmpeg -v error -y -i "$clip" -vf 'trim=start=2.4:end=14.96,setpts=2*(PTS-STARTPTS),crop=960:720:0:302,scale=1200:900:flags=lanczos' -an -pix_fmt yuv420p -c:v libx264 -crf 14 -movflags +faststart v5/slow.mp4
python3 v5/check.py "$clip"
for t in 5.88 8.56 12.56;do ffmpeg -v error -y -ss $t -i "$clip" -frames:v 1 "v5/still-$t.png";done
