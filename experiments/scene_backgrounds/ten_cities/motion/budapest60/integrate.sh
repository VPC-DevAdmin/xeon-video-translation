#!/usr/bin/env bash
# Usage from the repository root: bash .../integrate.sh TAKE.mp4 NEW_OUTPUT_DIR
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
export PYTHONPATH="$PWD/shared${PYTHONPATH:+:$PYTHONPATH}"
root="${SCENES:-$PWD/artifacts/scenes}"
src="${1:?expected a full minute of native video with synced audio}"
out="${2:?give a new output directory outside the scene folder}"
mkdir "$out"
python "$here/place.py" --root "$root" --source "$src" --out "$out/picture.mp4" \
    --ben3 "${BEN3:?set BEN3 to the local checkpoint}" --david "${DAVID:?set DAVID to the ONNX model}" \
    --device "${DEVICE:-cpu}" --provider "${PROVIDER:-CPUExecutionProvider}" --fade
ffmpeg -nostdin -n -v error -i "$out/picture.mp4" -i "$src" -i "$root/budapest-60/ambience.wav" \
    -filter_complex '[1:a:0]aresample=48000,apad,atrim=duration=60,aformat=channel_layouts=stereo[voice];[voice][2:a]amix=inputs=2:normalize=0:duration=first,alimiter=limit=0.94:level=false:latency=true,afade=t=in:d=0.32,afade=t=out:st=59.68:d=0.32[mix]' \
    -map 0:v:0 -map '[mix]' -c:v copy -c:a aac -b:a 224k -movflags +faststart "$out/final.mp4"
