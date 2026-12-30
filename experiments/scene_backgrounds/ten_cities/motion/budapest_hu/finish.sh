#!/bin/bash
# Run in the local review folder after sound.py and downloading silent.mp4.
set -euo pipefail
shasum -a 256 -c silent.sha256
name=Parth-Budapest-26B
ffmpeg -nostdin -v error -y -i silent.mp4 -i Hungarian.m4a -i "$name.hu.srt" \
  -map 0:v:0 -map 1:a:0 -map 2:s:0 -c:v copy -c:a copy -c:s mov_text \
  -metadata:s:a:0 language=hun -metadata:s:s:0 language=hun -disposition:s:0 0 \
  -metadata title='Parth | Budapest 26B | Magyar' \
  -metadata comment='Hungarian AI dub and lip sync with a composited Budapest backdrop.' \
  -movflags +faststart "$name-Hungarian.mp4"
ffprobe -v error -show_entries stream=index,codec_name,width,height,duration,nb_frames,r_frame_rate:stream_tags=language -of json "$name-Hungarian.mp4" >check.json
