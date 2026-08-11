#!/usr/bin/env bash
#SBATCH --job-name=signseg-p1meta
#SBATCH --partition=spark
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --gres=gpu:1
#SBATCH --exclude=ADUAED21032WKLX20,ADUAED21033WKLX27
#SBATCH --output=/media/cvpr/haomian/SignSegmentation/phase4_seg_train/logs/slurm-signseg-p1meta-%j.out
#SBATCH --error=/media/cvpr/haomian/SignSegmentation/phase4_seg_train/logs/slurm-signseg-p1meta-%j.out

set -euo pipefail

PROJECT_ROOT=/media/cvpr/haomian/SignSegmentation
TRAIN_ROOT="$PROJECT_ROOT/phase4_seg_train"
PYTHON_BIN=/media/cvpr/haomian/python_envs/signsegmentation/bin/python
BASE_CONFIG="$TRAIN_ROOT/configs/local_roi_train.yaml"
PHASE1_CONFIG="$TRAIN_ROOT/configs/local_roi_phase1_metadata_2gpu.yaml"

export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=online
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

if [[ -z "${WANDB_API_KEY:-}" ]] \
  && ! awk '$1 == "machine" && $2 == "api.wandb.ai" { found=1 } END { exit !found }' \
    "$HOME/.netrc" 2>/dev/null; then
  echo "ERROR: no W&B credential found in WANDB_API_KEY or ~/.netrc." >&2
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
echo "Label field: phase1_pseudo_gloss"
echo "Per-GPU batch: 32"
echo "Gradient accumulation: 2"
echo "Effective global batch: 128"
echo "Initialization: fresh Phase-4 model (no segmentation checkpoint)"

exec srun --kill-on-bad-exit=1 \
  "$PYTHON_BIN" main.py \
  --config "$BASE_CONFIG" "$PHASE1_CONFIG" \
  --train true \
  --no_test true \
  --evaluation bleu \
  --name local_roi_phase1_metadata \
  --seed 42
