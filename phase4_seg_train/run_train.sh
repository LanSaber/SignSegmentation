#!/bin/bash
# Phase 4 default training entrypoint (single variant)
#
# Usage:
#   ./run_train.sh [RUN_NAME] [SEED]
#
# Env vars:
#   LOG_DIR       lightning log dir (default: ./logs)
#   CONFIG        config yaml (default: configs/default.yaml -> single).
#                 Dataset roots (anno_root / feat_root / vid_root) are baked
#                 into the yaml by preprocess/04_build_spamo_annotations.py —
#                 pass its output via CONFIG=.../config.yaml.

set -euo pipefail
cd "$(dirname "$0")"

RUN_NAME="${1:-phase4_single}"
SEED="${2:-42}"
CONFIG="${CONFIG:-configs/default.yaml}"
LOG_DIR="${LOG_DIR:-./logs}"

mkdir -p "$LOG_DIR"

python main.py \
  --config "$CONFIG" \
  --train true \
  --logdir "$LOG_DIR" \
  --name "$RUN_NAME" \
  --seed "$SEED"
