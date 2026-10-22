#!/usr/bin/env bash
# Opt-in live test. Owns only the tunnels it starts and sessions the runner creates.
set -euo pipefail
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
remote=${ASSISTANT_TEST_SSH_HOST:-xe7740}
port=${ASSISTANT_TEST_HTTP_PORT:-3033}
out=${ASSISTANT_TEST_OUTPUT:-"$repo/artifacts/review/assistant-e2e-$(date +%Y%m%dT%H%M%S)"}
persona=${ASSISTANT_TEST_PERSONA:-2e53e791a3244c3dbb0daab56234d924}
mkdir -p "$out"
out=$(cd "$out" && pwd)
if [[ ! -d "$repo/frontend/node_modules/@playwright/test" ]]; then
  echo 'Install the pinned frontend dependencies and Playwright Chromium first.' >&2
  exit 2
fi
# The deployed browser-only TURN URL uses 3479. Fail rather than taking over any
# existing listener. Stop your existing demo tunnel before using this wrapper.
control_dir=$(mktemp -d /tmp/assistant-test.XXXXXX)
control_socket="$control_dir/ssh.sock"
cleanup() {
  if [[ -S "$control_socket" ]]; then ssh -S "$control_socket" -O exit "$remote" >/dev/null 2>&1 || true; fi
  rmdir "$control_dir" 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
# ASSISTANT_TEST_EXISTING_TUNNEL_PORT=3031 reuses an already-running demo tunnel that
# forwards that port to the frontend and 3479 to TURN, instead of opening a new one.
existing=${ASSISTANT_TEST_EXISTING_TUNNEL_PORT:-}
if [[ -n "$existing" ]]; then
  port=$existing
  echo "reusing existing tunnel on $port" >"$out/tunnel.log"
elif ! ssh -fN -M -S "$control_socket" -o BatchMode=yes -o ConnectTimeout=12 -o ExitOnForwardFailure=yes \
  -o ControlPersist=no \
  -L "$port:127.0.0.1:3030" -L 3479:127.0.0.1:3478 "$remote" >"$out/tunnel.log" 2>&1; then
  cat "$out/tunnel.log" >&2
  exit 2
fi
ready=0
for attempt in {1..30}; do
  if [[ -z "$existing" ]] && ! ssh -S "$control_socket" -O check "$remote" >/dev/null 2>&1; then cat "$out/tunnel.log" >&2; exit 2; fi
  if curl -fsS --max-time 2 "http://127.0.0.1:$port/api/health" >"$out/preflight.json"; then ready=1; break; fi
  sleep 1
done
[[ "$ready" == 1 ]] || { echo 'Test tunnel did not become ready.' >&2; exit 2; }
if [[ -n "${ASSISTANT_TEST_SPEECH:-}" ]]; then
  # Another question (mono PCM16 16 kHz) with its words in ASSISTANT_TEST_SPEECH_TEXT.
  cp "$ASSISTANT_TEST_SPEECH" "$out/speech.wav"
else
  ssh -o BatchMode=yes -o ConnectTimeout=12 -o ControlMaster=no -o ControlPath=none "$remote" \
    'docker exec polyglot-ingest-webrtc cat /models/avatar-warmup/speech.wav' >"$out/speech.wav"
fi
speech_text=${ASSISTANT_TEST_SPEECH_TEXT:-'Good morning everyone and thank you for joining today.'}
python_bin=${ASSISTANT_TEST_PYTHON:-python3}
if [[ "${ASSISTANT_TEST_EXPANDED:-false}" == true ]]; then
  "$python_bin" "$repo/frontend/tests/live/fetch-noise.py" --out "$out/noise"
  interruption=${ASSISTANT_TEST_INTERRUPTION_SPEECH:-"$out/interruption.wav"}
  if [[ -z "${ASSISTANT_TEST_INTERRUPTION_SPEECH:-}" ]]; then
    "$python_bin" "$repo/frontend/tests/live/make-interruption.py" --url "http://127.0.0.1:$port" --persona "$persona" --out "$out"
  fi
  "$python_bin" "$repo/frontend/tests/live/expand-fixtures.py" --speech "$out/speech.wav" \
    --text 'Good morning everyone and thank you for joining today.' --noise-dir "$out/noise" \
    --out "$out/fixtures" --interruption-speech "$interruption" --soak-seconds "${ASSISTANT_TEST_SOAK_SECONDS:-300}"
  default_cases=real-0232,real-0671,real-0840,real-speech-20,real-speech-10,real-speech-0,interrupt,soak,soak-noise
else
  "$python_bin" "$repo/frontend/tests/live/make-fixtures.py" --speech "$out/speech.wav" \
    --text "$speech_text" --out "$out/fixtures" --timeout "${ASSISTANT_TEST_TURN_TIMEOUT:-60}"
  default_cases=voice,quiet,noise,noisy-voice
fi
# Hash the running files, not just the local checkout, without reading secrets.
ssh -o BatchMode=yes -o ConnectTimeout=12 -o ControlMaster=no -o ControlPath=none "$remote" \
  'docker exec polyglot-ingest-webrtc sha256sum /app/app/assistant.py /app/app/noise_gate.py /app/app/timeline.py /app/app/main.py /app/app/gpu_media.py /app/app/transition_cache.py && docker exec polyglot-backend sha256sum /app/app/api/assistant.py' >"$out/deployed-sha256.txt"
revision=$(git -C "$repo" rev-parse --short HEAD)
# This labels the harness source. Server release identity must also be recorded
# by the deployer; local HEAD alone is not proof of the remote deployed revision.
node "$repo/frontend/tests/live/assistant-e2e.cjs" --url "http://127.0.0.1:$port" \
  --persona "$persona" --fixtures "$out/fixtures/manifest.json" --out "$out/results" \
  --cases "${ASSISTANT_TEST_CASES:-$default_cases}" \
  --natural-transitions "${ASSISTANT_TEST_NATURAL_TRANSITIONS:-false}" \
  --transport "${ASSISTANT_TEST_TRANSPORT:-tcp}" --turn-url "${ASSISTANT_TEST_TURN_URL:-}" \
  --repeats "${ASSISTANT_TEST_REPEATS:-2}" --revision "harness-$revision" \
  --record "${ASSISTANT_TEST_RECORD:-true}" --voice-engine "${ASSISTANT_TEST_VOICE_ENGINE:-}" --buffer-ms "${ASSISTANT_TEST_BUFFER_MS:-}"
