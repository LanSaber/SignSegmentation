#!/usr/bin/env bash
# Train the PHOENIX rot6d CTC baseline on one local device.

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/media/cvpr/haomian/python_envs/signsegmentation/bin/python}"
RUN_NAME="${1:-phoenix_smplx_rot6d}"
OUTPUT_DIR="${OUTPUT_DIR:-$PROJECT_ROOT/ctc_baseline/runs/$RUN_NAME}"

cd "$PROJECT_ROOT"
exec "$PYTHON_BIN" -m ctc_baseline.train \
  --output-dir "$OUTPUT_DIR" \
  --device auto \
  --precision bf16 \
  --batch-size 64 \
  --epochs 150 \
  --seed 42
