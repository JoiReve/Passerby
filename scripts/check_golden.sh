#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN="${1:-$ROOT/build/release/passerby}"
GOLDEN="$ROOT/tests/golden/VideoSample_auto.csv"
OUT="$(mktemp "${TMPDIR:-/tmp}/passerby_golden.XXXXXX")"
trap 'rm -f "$OUT"' EXIT

if [[ ! -x "$BIN" ]]; then
    echo "golden: binary not found: $BIN (build first)" >&2
    exit 1
fi
if [[ ! -f "$GOLDEN" ]]; then
    echo "golden: missing $GOLDEN" >&2
    exit 1
fi

set +e
OPENCV_LOG_LEVEL=WARNING OPENCV_FORCE_DNN_ENGINE=3 \
    "$BIN" --no-show --dump "$OUT" \
    "$ROOT/models/yolov8n.onnx" "$ROOT/assets/VideoSample.mp4" >/dev/null
status=$?
set -e

if [[ $status -ne 0 ]]; then
    echo "golden: passerby exited with status $status" >&2
    exit 1
fi
if [[ ! -s "$OUT" ]]; then
    echo "golden: no CSV written to $OUT" >&2
    exit 1
fi

expected="$(sha256sum "$GOLDEN" | cut -d' ' -f1)"
actual="$(sha256sum "$OUT" | cut -d' ' -f1)"
if [[ "$actual" != "$expected" ]]; then
    echo "golden: MISMATCH" >&2
    echo "  expected: $expected" >&2
    echo "  actual:   $actual" >&2
    diff -u "$GOLDEN" "$OUT" | head -n 40 >&2 || true
    exit 1
fi

echo "golden: OK ($actual)"
