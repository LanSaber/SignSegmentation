#!/usr/bin/env bash
# Force-align PHOENIX glosses with a trained CTC checkpoint.

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/media/cvpr/haomian/python_envs/signsegmentation/bin/python}"
CHECKPOINT="${1:-$PROJECT_ROOT/ctc_baseline/runs/phoenix_smplx_rot6d/checkpoints/best.pt}"
SPLIT="${2:-val}"

cd "$PROJECT_ROOT"
exec "$PYTHON_BIN" -m ctc_baseline.align \
  --checkpoint "$CHECKPOINT" \
  --splits "$SPLIT" \
  --device auto \
  --batch-size 32 \
  --min-segment-frames 4
