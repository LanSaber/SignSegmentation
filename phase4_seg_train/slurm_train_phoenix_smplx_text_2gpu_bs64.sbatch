#!/usr/bin/env bash
#SBATCH --job-name=signseg-phx-text
#SBATCH --partition=spark
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --gres=gpu:1
#SBATCH --exclude=ADUAED21032WKLX20,ADUAED21033WKLX27
#SBATCH --output=/media/cvpr/haomian/SignSegmentation/phase4_seg_train/logs/slurm-signseg-phx-text-%j.out
#SBATCH --error=/media/cvpr/haomian/SignSegmentation/phase4_seg_train/logs/slurm-signseg-phx-text-%j.out

set -euo pipefail

PROJECT_ROOT=/media/cvpr/haomian/SignSegmentation
TRAIN_ROOT="$PROJECT_ROOT/phase4_seg_train"
PYTHON_BIN=/media/cvpr/haomian/python_envs/signsegmentation/bin/python
CONFIG="$TRAIN_ROOT/configs/phoenix_smplx_rot6d_text.yaml"
KEY_FILE="$PROJECT_ROOT/key"

export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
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

cd "$TRAIN_ROOT"
echo "Job ID: $SLURM_JOB_ID"
echo "Nodes: $SLURM_NODELIST"
echo "Input: normalized 256-D SMPL-X rot6d at 20 FPS"
echo "Target: PHOENIX-2014T spoken German text"
echo "Per-GPU batch: 64; ranks: 2; effective global batch: 128"
echo "W&B mode: online"
echo "Initialization: fresh Phase-4 model (no gloss checkpoint)"

exec srun --kill-on-bad-exit=1 \
  "$PYTHON_BIN" main.py \
  --config "$CONFIG" \
  --train true \
  --no_test true \
  --evaluation bleu \
  --name phoenix_smplx_rot6d_text \
  --seed 42 \
  --warmup 450
