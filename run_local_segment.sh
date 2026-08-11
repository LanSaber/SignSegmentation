#!/usr/bin/env bash
# Run ROI-based segmentation locally.
#
# Usage:
#   ./run_local_segment.sh [MODE] [NUM_SAMPLES] [OUTPUT_DIR]
#
# Defaults intentionally process one sample. Pass NUM_SAMPLES=0 for the full
# split. Set SAMPLE_INDICES=0,4,8 to select exact annotation indices.

set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
PYTHON="${PYTHON:-/media/cvpr/haomian/python_envs/signsegmentation/bin/python}"
MODE="${1:-test}"
NUM_SAMPLES="${2:-1}"
OUTPUT_DIR="${3:-$ROOT/phase5_segment/outputs/local_roi_${MODE}}"
DEVICE="${DEVICE:-cuda}"
CKPT="$ROOT/assets/checkpoints/how2sign_contrastive_single/best_bleu4-epoch=00023-step=0062352-bleu4=21.81.ckpt"
CONFIG="$ROOT/phase5_segment/configs/local_roi_segment.yaml"

export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"

args=(
  "$PYTHON" "$ROOT/phase5_segment/scripts/segment_alignment.py"
  --ckpt "$CKPT"
  --config "$CONFIG"
  --mode "$MODE"
  --device "$DEVICE"
  --output_dir "$OUTPUT_DIR"
)
if [ -n "${SAMPLE_INDICES:-}" ]; then
  args+=(--sample_indices "$SAMPLE_INDICES")
else
  args+=(--num_samples "$NUM_SAMPLES")
fi

cd "$ROOT/phase5_segment"
exec "${args[@]}"
