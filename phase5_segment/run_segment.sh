#!/bin/bash
# Phase 5 default segmentation inference (single variant)
#
# Usage:
#   ./run_segment.sh CKPT OUT_DIR [CONFIG]
#
# Produces:
#   $OUT_DIR/segmentation_log.json  (list of per-video segments)
#
# Env vars:
#   MIN_WORD_FRAMES     soft-target minimum width per word segment
#                       (default: 12). Pass 2 tries to grow each segment
#                       to at least this width when neighbours leave room;
#                       when they don't, the segment stays between
#                       MIN_WORD_FRAMES_FALLBACK and this value. Set 0 to
#                       disable.
#   MIN_WORD_FRAMES_FALLBACK  hard floor (default: 10). Pass 1 places
#                       every segment at exactly this width, which
#                       guarantees feasibility whenever the video is long
#                       enough. A segment is only invalidated when it
#                       cannot fit at this floor. Set equal to
#                       MIN_WORD_FRAMES to disable the graceful-floor
#                       behavior.
#   MAX_WORD_FRAMES     maximum original-frame count per word segment
#                       (default: 50). Strictly enforced. Pass 0 to disable.
#   MAX_OVERLAP_FRAMES  maximum pairwise overlap (in original frames) between
#                       any two per-word segments in the same sentence
#                       (default: 2). Placement order is descending score.
#                       Pass a negative value to disable this constraint and
#                       fall back to the older enforce_word_frame_bounds
#                       behavior (which may leave segments overlapping).

set -euo pipefail
cd "$(dirname "$0")"

CKPT="${1:?CKPT path required}"
OUT_DIR="${2:?OUT_DIR required}"
CONFIG="${3:-configs/default.yaml}"
MIN_WORD_FRAMES="${MIN_WORD_FRAMES:-12}"
MIN_WORD_FRAMES_FALLBACK="${MIN_WORD_FRAMES_FALLBACK:-10}"
MAX_WORD_FRAMES="${MAX_WORD_FRAMES:-50}"
MAX_OVERLAP_FRAMES="${MAX_OVERLAP_FRAMES:-2}"

mkdir -p "$OUT_DIR"

python scripts/segment_alignment.py \
  --ckpt "$CKPT" \
  --config "$CONFIG" \
  --mode test \
  --num_samples 0 \
  --min_word_frames "$MIN_WORD_FRAMES" \
  --min_word_frames_fallback "$MIN_WORD_FRAMES_FALLBACK" \
  --max_word_frames "$MAX_WORD_FRAMES" \
  --max_overlap_frames "$MAX_OVERLAP_FRAMES" \
  --output_dir "$OUT_DIR"
