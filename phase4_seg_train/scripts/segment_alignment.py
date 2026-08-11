#!/usr/bin/env python3
"""
Segment sign language videos based on OT alignment results.

Algorithm (greedy left-to-right on downsampled frames):
  1. Load model, compute OT alignment [M, K] on downsampled frames
  2. Filter content tokens (exclude NULL, punctuation, </s>)
  3. For each content token in order:
     a. Among *remaining* downsampled frames, find where this token is argmax
     b. Group those frames into contiguous intervals
     c. Pick the interval with the highest total probability
     d. Mark those frames as used
  4. Map each downsampled interval back to original frame range
     via attention pooling weights
  5. Output log (JSON + text) with per-video segmentation results

Usage:
  python scripts/segment_alignment.py \
      --ckpt logs/.../checkpoints/last.ckpt \
      --config configs/how2sign_contrastive.yaml \
      --num_samples 10 \
      --output_dir outputs/segmentation
"""

import os
import sys
import json
import argparse
from pathlib import Path
from datetime import datetime

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from visualize_alignment import (
    load_config,
    build_model,
    load_annotations,
    load_spatial_feature,
    normalize_text,
    build_content_mask,
    filter_alignment,
    run_alignment_for_sample,
)


# ---------------------------------------------------------------------------
# Greedy segmentation
# ---------------------------------------------------------------------------

def group_contiguous(frames):
    """Group sorted frame indices into contiguous (start, end) intervals."""
    if len(frames) == 0:
        return []
    frames = sorted(frames)
    intervals = []
    s = frames[0]
    prev = s
    for m in frames[1:]:
        if m == prev + 1:
            prev = m
        else:
            intervals.append((s, prev + 1))
            s = m
            prev = m
    intervals.append((s, prev + 1))
    return intervals


def greedy_segment_downsampled(alignment_raw, content_mask):
    """
    Greedy left-to-right segmentation on downsampled frames.

    For each content token (in tokenisation order):
      1. Among remaining (available) downsampled frames, find frames where
         this token has the highest re-normalised probability (argmax).
      2. Group those frames into contiguous intervals.
      3. Pick the interval with the highest total probability.
      4. Remove those frames from the available pool.

    If no argmax frames exist (all dominated by other tokens), fall back
    to the single available frame with the highest probability for this token.

    Args:
        alignment_raw: [M, K]  raw OT alignment matrix
        content_mask:  [K]     bool array (True = content token)

    Returns:
        list of (tok_col, m_start, m_end, score)
        where tok_col is the column index in the [M, K] matrix.
    """
    M, K = alignment_raw.shape
    content_indices = np.where(content_mask)[0]

    # Zero non-content columns, re-normalise each row
    A = filter_alignment(alignment_raw, content_mask)  # [M, K]

    available = np.ones(M, dtype=bool)
    segments = []

    for tok_col in content_indices:
        avail_idx = np.where(available)[0]
        if len(avail_idx) == 0:
            # No frames left
            segments.append((int(tok_col), -1, -1, 0.0))
            continue

        # Frames where this token is argmax among content tokens
        argmax_frames = []
        for m in avail_idx:
            this_p = A[m, tok_col]
            max_p = A[m, content_indices].max()
            if this_p > 0 and this_p >= max_p:
                argmax_frames.append(int(m))

        if not argmax_frames:
            # Fallback: single frame with highest prob for this token
            probs = A[avail_idx, tok_col]
            best = avail_idx[probs.argmax()]
            score = float(probs.max())
            segments.append((int(tok_col), int(best), int(best + 1), score))
            available[best] = False
            continue

        # Group into contiguous intervals, pick the one with highest total score
        intervals = group_contiguous(argmax_frames)
        best_iv = max(intervals, key=lambda iv: float(A[iv[0]:iv[1], tok_col].sum()))
        s, e = best_iv
        score = float(A[s:e, tok_col].sum())

        segments.append((int(tok_col), int(s), int(e), score))
        available[s:e] = False

    return segments


# ---------------------------------------------------------------------------
# Map downsampled intervals -> original frames via attention pool weights
# ---------------------------------------------------------------------------

def enforce_word_frame_bounds(mapped, T_orig, min_frames=8, max_frames=75):
    """Clamp each per-word segment to [min_frames, max_frames] frames.

    The raw OT alignment gives each word the contiguous range where it is
    argmax in the downsampled space; after `map_segments_to_original` this
    often resolves to only 1–3 original frames for short signs and can
    stretch to hundreds of frames for sustained ones. Downstream pose/VQ
    encoders need a bounded window per clip, so:

      (a) Short segments are grown outward (symmetric when possible) until
          they reach `min_frames`, subject to:
            1. Never cross neighboring words' boundaries.
            2. Never leave the video range [0, T_orig).
            3. If only one side has room, use that side.
          Segments squeezed between neighbors stay at their original width —
          they are **never dropped**.
      (b) Long segments are trimmed inward symmetrically around their
          midpoint until they reach `max_frames`.

    `min_frames = 0` disables (a); `max_frames <= 0` disables (b).

    Input:
        mapped: list of (tok_col, ms, me, orig_start, orig_end, score).
                Segments with orig_start < 0 are passed through untouched.

    Output:
        list in the same shape with orig_start / orig_end widened or
        trimmed.
    """
    if not mapped:
        return list(mapped)
    do_min = min_frames and min_frames > 0
    do_max = max_frames and max_frames > 0
    if not (do_min or do_max):
        return list(mapped)

    # Order mapped segments by original start; remember their position so we
    # can write back in place.
    indexed = list(enumerate(mapped))
    usable = [(pos, tup) for pos, tup in indexed if tup[3] >= 0]
    if not usable:
        return list(mapped)
    usable.sort(key=lambda x: x[1][3])

    # Current (start, end) after any expansion; updated iteratively so we can
    # test against neighbors that were just grown too.
    cur = [[tup[3], tup[4]] for _, tup in usable]

    def _grow(i):
        s, e = cur[i]
        dur = e - s
        if dur >= min_frames:
            return
        need = min_frames - dur
        left_bound = 0 if i == 0 else cur[i - 1][1]
        right_bound = T_orig if i == len(cur) - 1 else cur[i + 1][0]
        avail_left = max(0, s - left_bound)
        avail_right = max(0, right_bound - e)
        if avail_left + avail_right <= 0:
            return

        grow_left = min(need // 2, avail_left)
        grow_right = min(need - grow_left, avail_right)
        leftover = need - grow_left - grow_right
        if leftover > 0:
            extra_left = min(leftover, avail_left - grow_left)
            grow_left += extra_left
        cur[i] = [s - grow_left, e + grow_right]

    def _shrink(i):
        s, e = cur[i]
        dur = e - s
        if dur <= max_frames:
            return
        excess = dur - max_frames
        trim_left = excess // 2
        trim_right = excess - trim_left
        cur[i] = [s + trim_left, e - trim_right]

    if do_min:
        # Two passes: first pass sets baseline widths; second pass re-uses
        # gaps opened by widened neighbors.
        for _ in range(2):
            for i in range(len(cur)):
                _grow(i)
    if do_max:
        for i in range(len(cur)):
            _shrink(i)

    out = list(mapped)
    for k, (pos, tup) in enumerate(usable):
        new_s, new_e = cur[k]
        tc, ms, me, _os, _oe, sc = tup
        out[pos] = (tc, ms, me, int(new_s), int(new_e), sc)
    return out


# Keep the old name as a thin alias for backward compatibility.
def enforce_min_word_frames(mapped, T_orig, min_frames=8):
    return enforce_word_frame_bounds(mapped, T_orig, min_frames=min_frames, max_frames=0)


def map_segments_to_original(segments, attn_weights, rel_threshold=0.01):
    """
    Convert downsampled-frame intervals to original-frame intervals
    using the chained attention pooling weights.

    For each segment [m_start, m_end):
      - Aggregate attention:  agg[t] = sum_{m in interval} attn_weights[m, t]
      - Original range = frames where agg >= peak * rel_threshold

    Args:
        segments:      list of (tok_col, m_start, m_end, score)
        attn_weights:  [M, T_orig]  numpy array
        rel_threshold: fraction of peak weight to include (default 1%)

    Returns:
        list of (tok_col, m_start, m_end, orig_start, orig_end, score)
    """
    result = []
    for tok_col, ms, me, score in segments:
        if ms < 0:
            result.append((tok_col, ms, me, -1, -1, score))
            continue

        # Sum attention weights over the downsampled interval
        agg = attn_weights[ms:me, :].sum(axis=0)  # [T_orig]
        peak = agg.max()
        if peak <= 0:
            result.append((tok_col, ms, me, -1, -1, score))
            continue

        thresh = peak * rel_threshold
        active = np.where(agg >= thresh)[0]
        orig_s = int(active[0])
        orig_e = int(active[-1] + 1)

        result.append((tok_col, ms, me, orig_s, orig_e, score))

    return result


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Segment videos via greedy OT alignment")
    parser.add_argument("--ckpt", type=str, required=True, help="Path to checkpoint")
    parser.add_argument("--config", type=str, default="configs/how2sign_contrastive.yaml")
    parser.add_argument("--mode", type=str, default="val", choices=["train", "val", "test"])
    parser.add_argument("--num_samples", type=int, default=0, help="0 = all samples")
    parser.add_argument("--sample_indices", type=str, default=None,
                        help="Comma-separated sample indices (overrides num_samples)")
    parser.add_argument("--output_dir", type=str, default="outputs/segmentation")
    parser.add_argument("--device", type=str,
                        default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--min_word_frames", type=int, default=8,
                        help="Minimum original-frame count per word segment. "
                             "Short segments are padded outward up to this length, "
                             "without crossing neighbor boundaries or video bounds. "
                             "Set 0 to disable.")
    parser.add_argument("--max_word_frames", type=int, default=75,
                        help="Maximum original-frame count per word segment. "
                             "Long segments are trimmed symmetrically around their "
                             "midpoint until they reach this length. Set 0 to disable.")
    args = parser.parse_args()

    # Resolve paths relative to project root
    ckpt_path = str(PROJECT_ROOT / args.ckpt) if not os.path.isabs(args.ckpt) else args.ckpt
    config_path = str(PROJECT_ROOT / args.config) if not os.path.isabs(args.config) else args.config

    config = load_config(config_path)
    device = torch.device(args.device)

    print(f"Config:     {config_path}")
    print(f"Checkpoint: {ckpt_path}")
    print(f"Device:     {device}")

    # ---- Load model ----
    print("Loading model ...")
    model = build_model(config, ckpt_path, device)
    print("Model loaded.")

    # ---- Dataset paths ----
    data_params = config["data"]["params"]
    mode_key = "validation" if args.mode == "val" else args.mode
    ds_params = data_params[mode_key]["params"]
    anno_root = ds_params["anno_root"]
    feat_root = ds_params["feat_root"]
    spatial_postfix = ds_params.get("spatial_postfix", "_s2wrapping")
    feature_format = ds_params.get("feature_format", "npy")
    roi_pooling = ds_params.get("roi_pooling", "mean")
    roi_missing_frame_policy = ds_params.get(
        "roi_missing_frame_policy", "nearest"
    )

    annotations = load_annotations(anno_root, mode=args.mode)
    print(f"Loaded {len(annotations)} annotations (mode={args.mode})")

    # Feature dir: How2Sign splits features by train/dev(val)/test subdirs;
    # OpenASL stores everything flat under feat_root. Probe the split
    # subdirs first and fall back to the flat layout.
    feat_root_path = Path(feat_root)
    subdir_candidates = ["dev", "val"] if args.mode == "val" else [args.mode]
    feat_dir = None
    for sub in subdir_candidates:
        cand = feat_root_path / sub
        if cand.exists():
            feat_dir = cand
            break
    if feat_dir is None:
        feat_dir = feat_root_path  # flat layout (OpenASL)
    print(f"Feature dir: {feat_dir}")

    # ---- Sample indices ----
    if args.sample_indices:
        indices = [int(x.strip()) for x in args.sample_indices.split(",")]
    elif args.num_samples > 0:
        indices = list(range(min(args.num_samples, len(annotations))))
    else:
        indices = list(range(len(annotations)))

    max_frame_len = config["model"]["params"].get("max_frame_len", 512)
    output_dir = str(PROJECT_ROOT / args.output_dir) if not os.path.isabs(args.output_dir) else args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    # ---- Process samples ----
    all_results = []

    for idx in indices:
        item = annotations[idx]
        file_id = item.get("fileid") or item.get("id")
        text = normalize_text(item.get("text", ""))

        print(f"\n[{idx}] {file_id}")
        print(f"  text: {text}")

        try:
            pixel_value = load_spatial_feature(
                feat_dir,
                file_id,
                item,
                postfix=spatial_postfix,
                feature_format=feature_format,
                roi_pooling=roi_pooling,
                roi_missing_frame_policy=roi_missing_frame_policy,
            )
        except FileNotFoundError as e:
            print(f"  SKIP: {e}")
            continue

        T_orig = pixel_value.shape[0]
        print(f"  frames: {T_orig}")

        # Run alignment pipeline
        result = run_alignment_for_sample(
            model=model,
            pixel_value=pixel_value,
            text=text,
            device=device,
            max_frame_len=max_frame_len,
        )

        tokens = result["tokens"]
        all_labels = ["[NULL]"] + tokens  # length K
        content_mask = result["content_mask"]  # [K]
        content_indices = np.where(content_mask)[0]
        content_labels = [all_labels[i] for i in content_indices]

        A = result["alignment"][0].numpy()   # [M, K]
        W = result["attn_weights"]
        W_np = W[0].numpy() if W is not None else None  # [M, T_orig]

        # ---- Greedy segmentation on downsampled frames ----
        segments = greedy_segment_downsampled(A, content_mask)

        # ---- Map to original frames ----
        if W_np is not None:
            mapped = map_segments_to_original(segments, W_np)
        else:
            mapped = [(tc, ms, me, -1, -1, sc) for tc, ms, me, sc in segments]

        # ---- Clamp per-word segments to [min_word_frames, max_word_frames] ----
        mapped = enforce_word_frame_bounds(
            mapped, int(T_orig),
            min_frames=args.min_word_frames,
            max_frames=args.max_word_frames,
        )

        # ---- Build log record ----
        seg_records = []
        for tok_col, ms, me, os_, oe, score in mapped:
            label = all_labels[tok_col] if 0 <= tok_col < len(all_labels) else f"?{tok_col}"
            seg_records.append({
                "token": label,
                "token_col": int(tok_col),
                "ds_start": int(ms),
                "ds_end": int(me),
                "orig_start": int(os_),
                "orig_end": int(oe),
                "score": round(score, 4),
            })

        record = {
            "index": idx,
            "fileid": file_id,
            "text": text,
            "content_tokens": content_labels,
            "num_orig_frames": int(result["num_orig_frames"]),
            "num_downsampled": int(result["num_downsampled"]),
            "null_ratio": round(float(result["null_ratio"]), 4),
            "segments": seg_records,
        }
        all_results.append(record)

        # Print compact summary
        print(f"  tokens ({len(content_labels)}): {' | '.join(content_labels)}")
        print(f"  downsampled frames: {result['num_downsampled']},  segments: {len(seg_records)}")
        for s in seg_records:
            ds_str = f"[{s['ds_start']:3d},{s['ds_end']:3d})" if s['ds_start'] >= 0 else "  [N/A] "
            orig_str = f"[{s['orig_start']:4d},{s['orig_end']:4d})" if s['orig_start'] >= 0 else "  [N/A]  "
            print(f"    {s['token']:20s}  ds={ds_str}  orig={orig_str}  score={s['score']:.4f}")

    # ---- Save JSON log ----
    json_path = os.path.join(output_dir, "segmentation_log.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    print(f"\nJSON log: {json_path}")

    # ---- Save human-readable text log ----
    txt_path = os.path.join(output_dir, "segmentation_log.txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        f.write(f"Segmentation Log  {ts}\n")
        f.write(f"Checkpoint: {ckpt_path}\n")
        f.write(f"Config:     {config_path}\n")
        f.write(f"Mode:       {args.mode}\n")
        f.write(f"Samples:    {len(all_results)}\n")
        f.write(f"{'=' * 80}\n\n")

        for r in all_results:
            f.write(f"[{r['index']}] {r['fileid']}\n")
            f.write(f"  Text: {r['text']}\n")
            f.write(f"  Content tokens: {' | '.join(r['content_tokens'])}\n")
            f.write(f"  Frames: {r['num_orig_frames']}  (downsampled: {r['num_downsampled']})\n")
            f.write(f"  NULL ratio: {r['null_ratio']}\n")
            f.write(f"  Segments ({len(r['segments'])}):\n")
            for s in r["segments"]:
                ds_str = f"[{s['ds_start']:3d},{s['ds_end']:3d})" if s['ds_start'] >= 0 else "[N/A]"
                orig_str = f"[{s['orig_start']:4d},{s['orig_end']:4d})" if s['orig_start'] >= 0 else "[N/A]"
                f.write(f"    {s['token']:20s}  orig={orig_str}  ds={ds_str}  score={s['score']:.4f}\n")
            f.write("\n")

    print(f"Text log:  {txt_path}")
    print(f"\nDone. Processed {len(all_results)} samples.")


if __name__ == "__main__":
    main()
