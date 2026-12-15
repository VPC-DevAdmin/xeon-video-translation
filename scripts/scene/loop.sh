#!/bin/bash
# loop.sh NAME : scenes/NAME-a.mp4 (+ NAME-b.mp4 bridge if present) -> out/NAME-loop.mp4, 1080p 25 fps, seamless when the bridge exists
cd /work2; n=$1
if [ -f scenes/$n-b.mp4 ]; then
  ffmpeg -v error -y -i scenes/$n-a.mp4 -i scenes/$n-b.mp4 -filter_complex "[1:v]trim=start_frame=1:end_frame=80,setpts=PTS-STARTPTS[b];[0:v]split[a0][a1];[a1]trim=end_frame=4,setpts=PTS-STARTPTS[w];[a0][b][w]concat=n=3:v=1,minterpolate=fps=25:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1,trim=end_frame=250,scale=1920:1080:flags=lanczos" -c:v libx264 -crf 12 -pix_fmt yuv420p out/$n-loop.mp4
else
  ffmpeg -v error -y -i ${2:-scenes/$n-a.mp4} -vf "minterpolate=fps=25:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1,scale=1920:1080:flags=lanczos" -c:v libx264 -crf 12 -pix_fmt yuv420p out/$n-loop.mp4
fi
