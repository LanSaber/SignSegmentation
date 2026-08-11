#!/usr/bin/env bash
#SBATCH --job-name=signseg-ctc-phx-wb
#SBATCH --partition=spark
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --gres=gpu:1
#SBATCH --exclude=ADUAED21032WKLX20,ADUAED21033WKLX27
#SBATCH --output=/media/cvpr/haomian/SignSegmentation/ctc_baseline/logs/slurm-signseg-ctc-phx-wb-%j.out
#SBATCH --error=/media/cvpr/haomian/SignSegmentation/ctc_baseline/logs/slurm-signseg-ctc-phx-wb-%j.out

set -euo pipefail

PROJECT_ROOT=/media/cvpr/haomian/SignSegmentation
PYTHON_BIN=/media/cvpr/haomian/python_envs/signsegmentation/bin/python
KEY_FILE="$PROJECT_ROOT/key"
RUN_NAME="${RUN_NAME:-phoenix_smplx_rot6d_ctc_${SLURM_JOB_ID}}"
OUTPUT_DIR="$PROJECT_ROOT/ctc_baseline/runs/$RUN_NAME"
WANDB_PROJECT_NAME="${WANDB_PROJECT_NAME:-signseg-ctc-phoenix}"
WANDB_RUN_NAME="${WANDB_RUN_NAME:-$RUN_NAME}"
WANDB_RUN_ID="${WANDB_RUN_ID:-signseg-ctc-phx-${SLURM_JOB_ID}}"

export PYTHONUNBUFFERED=1
export PYTHONNOUSERSITE=1
export WANDB_MODE=online
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

if [[ -z "${WANDB_API_KEY:-}" ]]; then
  if [[ ! -r "$KEY_FILE" ]]; then
    echo "ERROR: W&B key file is not readable: $KEY_FILE" >&2
    exit 1
  fi
  WANDB_API_KEY="$($PYTHON_BIN -c '
import re
import sys
for raw in open(sys.argv[1], encoding="utf-8"):
    line = raw.strip()
    if not line or line.startswith("#"):
        continue
    value = line.split("=", 1)[1].strip() if "=" in line else line
    value = value.strip("\"\047 ")
    if re.fullmatch(r"[A-Za-z0-9_-]{32,}", value):
        print(value)
        break
else:
    raise SystemExit("No valid W&B API key found")
' "$KEY_FILE")"
  export WANDB_API_KEY
fi

mapfile -t ALLOCATED_NODES < <(scontrol show hostnames "$SLURM_NODELIST")
export MASTER_ADDR="${ALLOCATED_NODES[0]}"
export MASTER_PORT="$((20000 + SLURM_JOB_ID % 20000))"
export WORLD_SIZE="$SLURM_NTASKS"

unset NCCL_ASYNC_ERROR_HANDLING
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_DEBUG=WARN
export NCCL_SOCKET_IFNAME=enP7s7
export GLOO_SOCKET_IFNAME=enP7s7
export NCCL_IB_DISABLE=1

mkdir -p "$OUTPUT_DIR/wandb"
cd "$PROJECT_ROOT"
echo "Job ID: $SLURM_JOB_ID"
echo "Nodes: $SLURM_NODELIST"
echo "Output: $OUTPUT_DIR"
echo "W&B project: $WANDB_PROJECT_NAME"
echo "W&B run: $WANDB_RUN_NAME"
echo "Input: standardized 256-D PHOENIX SMPL-X rot6d at full 20 FPS"
echo "Target: exact PHOENIX gloss; CTC blank id 0"
echo "Per-GPU batch: 64; global batch: $((64 * WORLD_SIZE))"

exec srun --kill-on-bad-exit=1 \
  "$PYTHON_BIN" -m ctc_baseline.wandb_train \
  --wandb-project "$WANDB_PROJECT_NAME" \
  --wandb-run-name "$WANDB_RUN_NAME" \
  --wandb-id "$WANDB_RUN_ID" \
  --wandb-dir "$OUTPUT_DIR/wandb" \
  -- \
  --output-dir "$OUTPUT_DIR" \
  --device cuda \
  --precision bf16 \
  --batch-size 64 \
  --num-workers 8 \
  --epochs 150 \
  --seed 42
