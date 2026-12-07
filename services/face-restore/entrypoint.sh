#!/bin/bash
# The attention operator is compiled against this container's PyTorch on first start.
set -e
build=/opt/flashvsr_build
if [ ! -f "$build/.installed" ]; then
  rm -rf "$build" && cp -r "$FLASHVSR_ROOT/operators/flashvsr_attn" "$build"
  pip install -q --root-user-action=ignore "$build" --no-build-isolation --no-deps
  touch "$build/.installed"
fi
exec uvicorn app.main:app --host 0.0.0.0 --port 8000
