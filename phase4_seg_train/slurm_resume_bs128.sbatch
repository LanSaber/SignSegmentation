#!/usr/bin/env bash
#SBATCH --job-name=signseg-bs128
#SBATCH --partition=spark
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --gres=gpu:1
#SBATCH --output=/media/cvpr/haomian/SignSegmentation/phase4_seg_train/logs/slurm-signseg-bs128-%j.out
#SBATCH --error=/media/cvpr/haomian/SignSegmentation/phase4_seg_train/logs/slurm-signseg-bs128-%j.out

set -euo pipefail

PROJECT_ROOT=/media/cvpr/haomian/SignSegmentation
TRAIN_ROOT="$PROJECT_ROOT/phase4_seg_train"
PYTHON_BIN=/media/cvpr/haomian/python_envs/signsegmentation/bin/python
RUN_DIR="$TRAIN_ROOT/logs/2026-07-25T00-06-28_local_roi_full"
OVERRIDE_CONFIG="$TRAIN_ROOT/configs/local_roi_resume_bs128.yaml"
RESUME_CHECKPOINT=last-v1.ckpt

export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

cd "$TRAIN_ROOT"

exec "$PYTHON_BIN" main.py \
  --resume "$RUN_DIR" \
  --ckpt "$RESUME_CHECKPOINT" \
  --config "$OVERRIDE_CONFIG" \
  --train true \
  --seed 42
