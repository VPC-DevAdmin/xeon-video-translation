#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../../.."
base=experiments/scene_backgrounds
export PYTHONPATH="shared:$base/benchmark:$base/seine_bridge:$base/london_lounge"
python3 "$base/ten_cities/study.py"
out=artifacts/review/ten-cities-01
python3 -c 'from pathlib import Path as P; d=P("artifacts/review/ten-cities-01"); (d/"index.html").write_text(P("experiments/scene_backgrounds/ten_cities/review.html").read_text().replace("__METRICS__", (d/"metrics.json").read_text()))'
if [[ "$(uname)" == Darwin ]]; then
    swift -module-cache-path "${TMPDIR:-/tmp}/ten-cities-swift" "$base/ten_cities/sheet.swift" "$out"
fi
