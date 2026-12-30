#!/usr/bin/env bash
# Run inside the output directory after exporting the plate and viewing copy.
set -euo pipefail
shasum -a 256 -c video.sha256
ffmpeg -v error -nostdin -y -i view.mp4 -i ambience.wav -map 0:v:0 -map 1:a:0 -c:v copy -c:a aac -b:a 224k -movflags +faststart Budapest-60s.mp4
ffmpeg -v error -nostdin -y -ss 11 -i Budapest-60s.mp4 -t 10 -c:v libx264 -crf 15 -c:a aac -b:a 192k -movflags +faststart Tram-crossing.mp4
shasum -a 256 plate.mp4 crossing.json scene.json rail.npy tram-light.csv ambience.wav >SHA256SUMS
