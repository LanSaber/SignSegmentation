#!/usr/bin/env bash
#SBATCH --job-name=ctc-toy-h2s-guava
#SBATCH --partition=spark
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=50G
#SBATCH --gres=gpu:1
#SBATCH --exclude=ADUAED21032WKLX20,ADUAED21033WKLX27
#SBATCH --output=/media/cvpr/haomian/SignSegmentation/ctc_baseline/logs/slurm-ctc-toy-h2s-guava-%j.out
#SBATCH --error=/media/cvpr/haomian/SignSegmentation/ctc_baseline/logs/slurm-ctc-toy-h2s-guava-%j.out

set -euo pipefail

PROJECT_ROOT=/media/cvpr/haomian/SignSegmentation
SOKE_ROOT=/media/cvpr/haomian/SOKE
PYTHON_BIN=/media/cvpr/haomian/python_envs/signsegmentation/bin/python
DATA_ROOT=/media/cvpr/haomian/data/toy_datasets/how2sign_4sentences_soke_upper_smplx_GUAVA
RUN_NAME="${RUN_NAME:-how2sign_4sentences_guava_ctc_${SLURM_JOB_ID}}"
OUTPUT_DIR="$PROJECT_ROOT/ctc_baseline/runs/$RUN_NAME"
VOCAB_PATH="$OUTPUT_DIR/gloss_vocab.json"

export PYTHONUNBUFFERED=1
export PYTHONNOUSERSITE=1
export WANDB_MODE=disabled
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

mkdir -p "$OUTPUT_DIR"
cd "$SOKE_ROOT"

echo "Job ID: $SLURM_JOB_ID"
echo "Dataset: $DATA_ROOT"
echo "Output: $OUTPUT_DIR"
echo "Protocol: deliberate four-sentence overfit; train split = val split = test"
echo "Input: normalized 133-D compact SMPL-X at native 24 FPS"
echo "Target: 34 unique whitespace-tokenized gloss labels + CTC blank"
echo "External logging: disabled"

"$PYTHON_BIN" -m flow.align.train_ctc \
  --data_dir "$DATA_ROOT" \
  --out_dir "$OUTPUT_DIR" \
  --vocab_path "$VOCAB_PATH" \
  --train_split test \
  --val_split test \
  --features motion \
  --batch_size 4 \
  --epochs 300 \
  --lr 1.0e-3 \
  --weight_decay 1.0e-5 \
  --warmup_epochs 10 \
  --dropout 0.1 \
  --model_dim 128 \
  --conv_layers 3 \
  --conv_kernel 5 \
  --lstm_hidden 128 \
  --lstm_layers 2 \
  --num_workers 0 \
  --device auto \
  --seed 42 \
  --grad_clip 5.0

"$PYTHON_BIN" -m flow.align.forced_align \
  --data_dir "$DATA_ROOT" \
  --checkpoint "$OUTPUT_DIR/checkpoints/best.pt" \
  --vocab_path "$VOCAB_PATH" \
  --out_dir "$OUTPUT_DIR/alignments" \
  --splits test \
  --features motion \
  --boundary_policy midpoint \
  --min_segment_frames 1 \
  --batch_size 4 \
  --device auto

echo "Toy CTC training and forced alignment completed: $OUTPUT_DIR"
