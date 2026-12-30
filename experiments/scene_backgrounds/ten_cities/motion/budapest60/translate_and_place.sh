#!/usr/bin/env bash
# End to end on the XE7740: translate a take with the product pipeline, then place the lip-synced
# speaker in the Budapest scene and mix the dubbed speech with the scene ambience.
#
# Usage, on the box, from a copy of the repository:
#   bash translate_and_place.sh TAKE.mp4 LANGUAGE WORKDIR [GPU]
#   PARENT_JOB=<job id> bash translate_and_place.sh TAKE.mp4 LANGUAGE WORKDIR [GPU]   # keep that job's speech, re-render the mouth only
#
# Needs the translation stack running (backend on 127.0.0.1:8088, LLM, MOSS voices, TBDub renderers,
# face restorers, face tracker) and the six locked scene files under $SCENES/budapest-60.
# DOCKER_ARGS adds mounts for Python libraries the image lacks; EXTRA_PYTHONPATH names them inside the container.
# See docs/budapest-60-translated-run.md for what this does and how it departs from docs/budapest-60.md.
set -euo pipefail
take="${1:?take}"; lang="${2:?target language code, for example hu}"; work="${3:?new working directory}"; gpu="${4:-0}"
here="$(cd "$(dirname "$0")" && pwd)"; repo="$(cd "$here/../../../../.." && pwd)"
api="${API:-http://localhost:8088}"; image="${IMAGE:-wow-gen:trailer}"
scenes="${SCENES:?directory that holds budapest-60/}"; ben3="${BEN3:?BEN3 checkpoint}"; david="${DAVID:?DAViD normals ONNX}"
jobs="${JOBS:-/data/docker/volumes/xeon-video-translation_jobs/_data}"
mkdir -p "$work/job" "$work/out"

# 1. Translation, cloned voice and lip-sync.
if [ -n "${PARENT_JOB:-}" ]; then
  reply=$(curl -s -m 300 -X POST "$api/jobs/$PARENT_JOB/revise" -H 'Content-Type: application/json' -d '{"from_stage":"lipsync"}')
else
  reply=$(curl -s -m 300 -X POST "$api/jobs" -F "video=@$take" --form-string "target_language=$lang" --form-string "mode=quality")
fi
id=$(printf '%s' "$reply" | python3 -c 'import sys,json; print(json.load(sys.stdin)["job_id"])')
echo "job $id"
while :; do
  state=$(curl -s -m 10 "$api/jobs/$id" | python3 -c 'import sys,json; d=json.load(sys.stdin); print(d.get("status"), d.get("error") or "")')
  case "$state" in completed*) break;; failed*|cancelled*) echo "job $state" >&2; exit 1;; esac
  sleep 2
done
docker run --rm -v "$jobs:/jobs:ro" -v "$work:/w" "$image" \
  cp "/jobs/$id/lipsynced.mp4" "/jobs/$id/translated_audio.wav" "/jobs/$id/translation.json" "/jobs/$id/quality_report.json" /w/job/

# 2. Length of the lip-synced take on the 25 fps grid. The plate runs uncut from frame 0.
frames=$(docker run --rm -v "$work:/w:ro" "$image" ffprobe -v error -count_frames -select_streams v:0 \
  -show_entries stream=nb_read_frames -of csv=p=0 /w/job/lipsynced.mp4 | tail -1)
seconds=$(python3 -c "print($frames/25)"); fade=$(python3 -c "print($frames/25-0.32)")

# 3. Matte, relight and finish in the scene, then one mix of speech and ambience.
# shellcheck disable=SC2086
docker run --rm --gpus "device=$gpu" ${DOCKER_ARGS:-} -v "$repo:/repo:ro" -v "$scenes:/scenes" -v "$work:/w" \
  -v "$(dirname "$ben3"):/ben3:ro" -v "$(dirname "$david"):/david:ro" \
  -e FRAMES="$frames" -e PYTHONPATH="/repo/shared:/repo/${here#"$repo"/}:/ben3${EXTRA_PYTHONPATH:+:$EXTRA_PYTHONPATH}" -w /w "$image" bash -c "
  python -u /repo/${here#"$repo"/}/place_short.py --root /scenes --source /w/job/lipsynced.mp4 --out /w/out/picture.mp4 \
    --ben3 /ben3/$(basename "$ben3") --david /david/$(basename "$david") --device cuda --provider ${PROVIDER:-CPUExecutionProvider} --fade &&
  ffmpeg -nostdin -n -v error -i /w/out/picture.mp4 -i /w/job/translated_audio.wav -i /scenes/budapest-60/ambience.wav -filter_complex \
    '[1:a:0]volume=${SPEECH_GAIN_DB:--1.5}dB,aresample=48000,apad,atrim=duration=$seconds,aformat=channel_layouts=stereo[voice];[2:a]atrim=duration=$seconds[amb];[voice][amb]amix=inputs=2:normalize=0:duration=first,alimiter=limit=0.94:level=false,afade=t=in:d=0.32,afade=t=out:st=$fade:d=0.32[mix]' \
    -map 0:v:0 -map '[mix]' -c:v copy -c:a aac -b:a 224k -movflags +faststart /w/out/final.mp4"
echo "$work/out/final.mp4"
