#!/bin/bash
# Headless full How2Sign ASL-gloss segmentation pipeline.
#
#   Stage 1 (env: base ) extract ASL gloss for train/val/test -> *_info_ml.npy
#   Stage 2 (-----------) config is configs/how2sign_aslgloss_full.yaml (static)
#   Stage 3 (env: spamo) run segment_alignment per split -> segmentation_log.json
#
# Resumable: each stage/split writes a .done marker under state/; re-running
# skips finished work. Safe to launch detached:
#   nohup ./run_full_aslgloss_pipeline.sh > logs/full_aslgloss_<ts>.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")"
ROOT="$(pwd)"

CKPT='/home/nyuair/junyi/code/SpaMo_h2s/logs/2026-04-17T00-32-43_how2sign_contrastive_single/checkpoints/best_bleu4-epoch=00023-step=0062352-bleu4=21.81.ckpt'
SRC_ANNO='/home/nyuair/junyi/code/SpaMo_h2s/preprocess/how2sign'
OUT_ANNO='/home/nyuair/junyi/code/SpaMo_h2s/preprocess/how2sign_aslgloss_full'
CONFIG='configs/how2sign_aslgloss_full.yaml'
OUT_DIR="$ROOT/outputs/seg_aslgloss_full"
STATE="$ROOT/state/aslgloss_full"
SPLITS=(train val test)

# segmentation frame-bound params (same defaults as run_segment.sh)
MIN_WORD_FRAMES=12
MIN_WORD_FRAMES_FALLBACK=10
MAX_WORD_FRAMES=50
MAX_OVERLAP_FRAMES=2

mkdir -p "$STATE" "$OUT_DIR" logs
source ~/miniconda3/etc/profile.d/conda.sh

ts() { date '+%Y-%m-%d %H:%M:%S'; }
log() { echo "[$(ts)] $*"; }

############################ Stage 1: extract ##########################
if [ -f "$STATE/stage1.done" ]; then
  log "Stage 1 already done -> skip"
else
  log "Stage 1: ASL-gloss extraction (env base) ..."
  conda activate base
  python scripts/preprocess/convert_how2sign_aslgloss.py \
      --src-dir "$SRC_ANNO" \
      --out-dir "$OUT_ANNO" \
      --splits "${SPLITS[@]}"
  rc=$?
  conda deactivate
  if [ $rc -ne 0 ]; then log "Stage 1 FAILED (rc=$rc) -> abort"; exit 1; fi
  # sanity: all three split files exist
  for s in "${SPLITS[@]}"; do
    if [ ! -f "$OUT_ANNO/${s}_info_ml.npy" ]; then
      log "Stage 1 missing $OUT_ANNO/${s}_info_ml.npy -> abort"; exit 1
    fi
  done
  touch "$STATE/stage1.done"
  log "Stage 1 DONE"
fi

############################ Stage 3: segment ##########################
log "Stage 3: segmentation (env spamo) ..."
conda activate spamo
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}

for s in "${SPLITS[@]}"; do
  if [ -f "$STATE/seg_${s}.done" ]; then
    log "  split=$s already segmented -> skip"; continue
  fi
  log "  split=$s : running segment_alignment ..."
  mkdir -p "$OUT_DIR/$s"
  python scripts/segment_alignment.py \
      --ckpt "$CKPT" \
      --config "$CONFIG" \
      --mode "$s" \
      --num_samples 0 \
      --min_word_frames "$MIN_WORD_FRAMES" \
      --min_word_frames_fallback "$MIN_WORD_FRAMES_FALLBACK" \
      --max_word_frames "$MAX_WORD_FRAMES" \
      --max_overlap_frames "$MAX_OVERLAP_FRAMES" \
      --output_dir "$OUT_DIR/$s"
  rc=$?
  if [ $rc -ne 0 ]; then
    log "  split=$s FAILED (rc=$rc) -> continue to next split"; continue
  fi
  if [ -f "$OUT_DIR/$s/segmentation_log.json" ]; then
    touch "$STATE/seg_${s}.done"
    log "  split=$s DONE -> $OUT_DIR/$s/segmentation_log.json"
  else
    log "  split=$s : no json produced, not marking done"
  fi
done

# overall done marker if all splits finished
all_done=1
for s in "${SPLITS[@]}"; do [ -f "$STATE/seg_${s}.done" ] || all_done=0; done
if [ $all_done -eq 1 ]; then touch "$STATE/ALL.done"; log "ALL DONE"; else log "FINISHED with some splits incomplete"; fi
