#!/usr/bin/env bash
#SBATCH --job-name=signseg-ctc-phx
#SBATCH --partition=spark
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --gres=gpu:1
#SBATCH --exclude=ADUAED21032WKLX20,ADUAED21033WKLX27
#SBATCH --output=/media/cvpr/haomian/SignSegmentation/ctc_baseline/logs/slurm-signseg-ctc-phx-%j.out
#SBATCH --error=/media/cvpr/haomian/SignSegmentation/ctc_baseline/logs/slurm-signseg-ctc-phx-%j.out

set -euo pipefail

PROJECT_ROOT=/media/cvpr/haomian/SignSegmentation
PYTHON_BIN=/media/cvpr/haomian/python_envs/signsegmentation/bin/python
RUN_NAME="${RUN_NAME:-phoenix_smplx_rot6d_${SLURM_JOB_ID}}"
OUTPUT_DIR="$PROJECT_ROOT/ctc_baseline/runs/$RUN_NAME"

export PYTHONUNBUFFERED=1
export PYTHONNOUSERSITE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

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

cd "$PROJECT_ROOT"
echo "Job ID: $SLURM_JOB_ID"
echo "Nodes: $SLURM_NODELIST"
echo "Output: $OUTPUT_DIR"
echo "Input: standardized 256-D PHOENIX SMPL-X rot6d at full 20 FPS"
echo "Target: exact PHOENIX gloss; CTC blank id 0"
echo "Per-GPU batch: 64; global batch: $((64 * WORLD_SIZE))"

exec srun --kill-on-bad-exit=1 \
  "$PYTHON_BIN" -m ctc_baseline.train \
  --output-dir "$OUTPUT_DIR" \
  --device cuda \
  --precision bf16 \
  --batch-size 64 \
  --num-workers 8 \
  --epochs 150 \
  --seed 42
