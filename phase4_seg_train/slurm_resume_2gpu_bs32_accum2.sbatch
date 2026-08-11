#!/usr/bin/env bash
#SBATCH --job-name=signseg-2g-b32a2
#SBATCH --partition=spark
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --gres=gpu:1
#SBATCH --exclude=ADUAED21032WKLX20,ADUAED21033WKLX27
#SBATCH --output=/media/cvpr/haomian/SignSegmentation/phase4_seg_train/logs/slurm-signseg-2g-b32a2-%j.out
#SBATCH --error=/media/cvpr/haomian/SignSegmentation/phase4_seg_train/logs/slurm-signseg-2g-b32a2-%j.out

set -euo pipefail

PROJECT_ROOT=/media/cvpr/haomian/SignSegmentation
TRAIN_ROOT="$PROJECT_ROOT/phase4_seg_train"
PYTHON_BIN=/media/cvpr/haomian/python_envs/signsegmentation/bin/python
RUN_DIR="$TRAIN_ROOT/logs/2026-07-25T00-06-28_local_roi_full"
OVERRIDE_CONFIG="$TRAIN_ROOT/configs/local_roi_resume_2gpu_bs32_accum2.yaml"
RESUME_CHECKPOINT=last-v1.ckpt

export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=online
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

if [[ -z "${WANDB_API_KEY:-}" ]]; then
  echo "ERROR: WANDB_API_KEY was not exported into the Slurm job environment." >&2
  exit 1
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
echo "World size: $WORLD_SIZE"
echo "Per-GPU batch: 32"
echo "Gradient accumulation: 2"
echo "Effective global batch: 128"
echo "Resume checkpoint: $RUN_DIR/checkpoints/$RESUME_CHECKPOINT"

exec srun --kill-on-bad-exit=1 \
  "$PYTHON_BIN" main.py \
  --resume "$RUN_DIR" \
  --ckpt "$RESUME_CHECKPOINT" \
  --config "$OVERRIDE_CONFIG" \
  --train true \
  --seed 42
