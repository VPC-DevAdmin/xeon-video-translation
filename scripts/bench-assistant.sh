#!/usr/bin/env bash
# Browser-side assistant benchmark: repeated voice turns + A/V sync markers through
# the real browser -> TURN -> XE7740 path, then a scorecard against a baseline run.
#
#   bash scripts/bench-assistant.sh                       # measure; prints the result directory
#   ASSISTANT_BENCH_BASELINE=artifacts/review/bench-X bash scripts/bench-assistant.sh
#
# The sync-probe case needs ASSISTANT_SYNC_PROBE=1 on the deployed ingest; without it
# that case fails visibly and the voice metrics are still collected.
set -euo pipefail
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
label=${ASSISTANT_BENCH_LABEL:-$(git -C "$repo" rev-parse --short HEAD)}
out=${ASSISTANT_TEST_OUTPUT:-"$repo/artifacts/review/bench-$label-$(date +%Y%m%dT%H%M%S)"}
ASSISTANT_TEST_OUTPUT="$out" \
ASSISTANT_TEST_CASES=${ASSISTANT_TEST_CASES:-voice,sync-probe} \
ASSISTANT_TEST_REPEATS=${ASSISTANT_TEST_REPEATS:-3} \
ASSISTANT_TEST_RECORD=${ASSISTANT_TEST_RECORD:-true} \
  bash "$repo/scripts/test-assistant-remote.sh" || status=$?
echo "results: $out/results"
if [[ -n "${ASSISTANT_BENCH_BASELINE:-}" ]]; then
  base=$ASSISTANT_BENCH_BASELINE; [[ -f "$base/summary.json" ]] || base="$base/results"
  python3 "$repo/frontend/tests/live/scorecard.py" --baseline "$base" ${ASSISTANT_BENCH_BASELINE_2:+--baseline "$ASSISTANT_BENCH_BASELINE_2"} --candidate "$out/results" \
    --out "$out/scorecard" --labels "$(basename "$(dirname "$base")"),$label"
fi
exit "${status:-0}"
