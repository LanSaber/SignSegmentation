#!/usr/bin/env bash
# Start phase 4 training against the local ROI feature sequences.
#
# Usage:
#   ./run_local_train.sh [RUN_NAME] [SEED]

set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
PYTHON="${PYTHON:-/media/cvpr/haomian/python_envs/signsegmentation/bin/python}"
RUN_NAME="${1:-local_roi_single}"
SEED="${2:-42}"
LOG_DIR="${LOG_DIR:-$ROOT/phase4_seg_train/logs}"
CONFIG="$ROOT/phase4_seg_train/configs/local_roi_train.yaml"

export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"

mkdir -p "$LOG_DIR"
cd "$ROOT/phase4_seg_train"
exec "$PYTHON" main.py \
  --config "$CONFIG" \
  --train true \
  --logdir "$LOG_DIR" \
  --name "$RUN_NAME" \
  --seed "$SEED"
