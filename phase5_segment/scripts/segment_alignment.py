#!/usr/bin/env python3
"""
Segment sign language videos based on OT alignment results.

Two decoding policies are available:

``preserve_null`` (default)
  Decode normalized original-frame probabilities with the model's NULL
  column retained. Confidence, NULL-margin, and minimum-duration gates can
  reject word frames without assigning them to another word.

``fill_all``
  Preserve the legacy greedy per-word decoder and post-processing that forces
  every inferred frame into a word segment. This is intended only for
  downstream consumers that require a complete word partition.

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

from visualize_alignment import (  # noqa: E402
    load_config,
    build_model,
    load_annotations,
    load_spatial_feature,
    normalize_text,
    filter_alignment,
    run_alignment_for_sample,
)
from segmentation_decoding import decode_preserve_null  # noqa: E402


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
        best_iv = max(intervals, key=lambda iv: float(A[iv[0] : iv[1], tok_col].sum()))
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
    return enforce_word_frame_bounds(
        mapped, T_orig, min_frames=min_frames, max_frames=0
    )


def enforce_overlap_and_bounds(
    mapped,
    T_orig,
    min_frames=12,
    max_frames=75,
    max_overlap=2,
    min_frames_fallback=None,
):
    """Re-place each per-word segment so that all three constraints hold:

      (a) width is in ``[min_frames_fallback or min_frames, max_frames]``
          (hard floor + hard ceiling);
      (b) pairwise original-frame overlap with every other placed segment
          is ``<= max_overlap`` (strict);
      (c) width tries to reach ``min_frames`` (the soft target) or the
          OT-preferred width, whichever is larger, subject to (a) and (b);
      (d) position stays close to the OT-derived centre.

    ``min_frames_fallback`` makes the floor graceful:

    * Pass 1 places every segment at width ``min_frames_fallback`` — a
      smaller value than ``min_frames``, guaranteeing packing feasibility
      whenever the video is long enough for
      ``N * (min_frames_fallback - max_overlap) + max_overlap`` frames.
    * Pass 2 walks the segments in descending score and tries to grow
      each toward ``max(min_frames, OT_width)`` (clamped at
      ``max_frames``). A segment may end up at any integer width in
      ``[min_frames_fallback, max_frames]`` depending on how much room
      its neighbours leave; in the best case it reaches
      ``min_frames`` or the full OT width.
    * A segment is only marked invalid if even Pass 1 (width
      ``min_frames_fallback``) cannot fit it.

    With ``min_frames_fallback = None`` (default) the function uses the
    old strict hard-min regime: Pass 1 tries ``min_frames`` and drops to
    invalid on failure.

    Two-pass greedy:

    * **Pass 1** (packing). Visit every segment in descending score order
      and place it at the minimum width (``min_frames``) centred as close
      to the OT anchor ``(orig_start + orig_end) / 2`` as the already-
      placed set allows. Using the minimum width guarantees that every
      token has a seat as long as the video is long enough for
      ``N * (min_frames - max_overlap) + max_overlap`` frames; high-score
      segments with large OT widths do not hog the video and starve the
      tail tokens (which was the failure mode of the single-pass
      solver).

    * **Pass 2** (growing). Revisit the same descending order and try to
      grow each placement outward toward its OT-preferred width (clamped
      to ``[min_frames, max_frames]``). Growth is limited on each side
      by the ``<= max_overlap`` constraint against every other placement:

        ``s_min = max_{j with p_s < s_i} (p_e - max_overlap)``
        ``e_max = min_{j with p_s > s_i} (p_s + max_overlap)``

      The segment is expanded symmetrically around its current centre and
      clipped to ``[s_min, e_max]``. This keeps the short-segment shape
      from Pass 1 for tokens that have no room, and yields the longer
      shape the OT asked for when neighbours leave room.

    If Pass 1 cannot find a seat for some segment (over-packed), it is
    marked invalid (``orig_start = orig_end = -1``); Pass 2 skips such
    segments.

    ``max_overlap`` must be a non-negative integer; pass ``>= T_orig``
    to effectively disable the overlap constraint while still enforcing
    the width bounds.

    Input:
        mapped: list of ``(tok_col, ms, me, orig_start, orig_end, score)``.
                Segments with ``orig_start < 0`` are passed through untouched.

    Output:
        a new list of the same length with adjusted ``orig_start``,
        ``orig_end``.
    """
    if not mapped:
        return list(mapped)

    T = int(T_orig)
    mn = max(1, int(min_frames) if min_frames else 1)
    mx = max(mn, int(max_frames) if max_frames else T)
    mx = min(mx, T)
    mo = max(0, int(max_overlap) if max_overlap is not None else 0)
    if min_frames_fallback is None:
        mn_fb = mn
    else:
        mn_fb = max(1, int(min_frames_fallback))
        mn_fb = min(mn_fb, mn)

    if mn_fb > T:
        # video too short to host even one segment of the required min width
        return list(mapped)

    # Place higher-score (more confident) segments first.
    order = sorted(
        (i for i, t in enumerate(mapped) if t[3] >= 0),
        key=lambda i: -mapped[i][5],
    )

    def _allowed_intervals(L, placed_iterable):
        """Return allowed integer s-intervals (inclusive endpoints) for a
        fresh segment of width ``L`` given the set of already-placed
        ``(p_s, p_e)`` tuples."""
        max_start = T - L
        if max_start < 0:
            return []
        allowed = [(0, max_start)]
        for p_s, p_e in placed_iterable:
            f_lo = p_s + mo - L + 1
            f_hi = p_e - mo - 1
            if f_lo > f_hi:
                continue
            nxt = []
            for a_lo, a_hi in allowed:
                if f_hi < a_lo or f_lo > a_hi:
                    nxt.append((a_lo, a_hi))
                    continue
                if a_lo < f_lo:
                    nxt.append((a_lo, f_lo - 1))
                if f_hi < a_hi:
                    nxt.append((f_hi + 1, a_hi))
            allowed = nxt
            if not allowed:
                break
        return allowed

    def _best_s_in(allowed, s_star):
        best_s, best_d = None, float("inf")
        for a_lo, a_hi in allowed:
            if s_star <= a_lo:
                cand = a_lo
            elif s_star >= a_hi:
                cand = a_hi
            else:
                cand = int(round(s_star))
                if cand < a_lo:
                    cand = a_lo
                elif cand > a_hi:
                    cand = a_hi
            d = abs(cand - s_star)
            if d < best_d:
                best_d = d
                best_s = cand
        return best_s

    # ------------------------------------------------------------------
    # Pass 1: place every segment at the hard-floor width ``mn_fb``,
    # centred near the OT anchor. Using the smallest allowed width gives
    # the greedy solver the best chance to fit all segments; Pass 2 then
    # upgrades widths toward ``mn`` / the OT preference.
    # ------------------------------------------------------------------
    segments = {}  # i -> (s, e) or None

    for i in order:
        _tc, _ms, _me, s0, e0, _sc = mapped[i]
        L = mn_fb
        anchor = (int(s0) + int(e0)) / 2.0
        placed_iter = [v for v in segments.values() if v is not None]
        allowed = _allowed_intervals(L, placed_iter)
        if not allowed:
            segments[i] = None
            continue
        s = _best_s_in(allowed, anchor - L / 2.0)
        segments[i] = (s, s + L)

    # ------------------------------------------------------------------
    # Pass 2: grow placements toward the OT-preferred width.
    # ------------------------------------------------------------------
    for i in order:
        cur = segments.get(i)
        if cur is None:
            continue
        cur_s, cur_e = cur
        cur_w = cur_e - cur_s
        _tc, _ms, _me, s0, e0, _sc = mapped[i]
        target_w = max(mn, min(mx, int(e0) - int(s0)))
        if target_w <= cur_w:
            continue

        s_min = 0
        e_max = T
        for ji, jv in segments.items():
            if ji == i or jv is None:
                continue
            p_s, p_e = jv
            # p_s == cur_s is impossible given Pass 1's mo < mn invariant
            # (same-start segments would overlap by at least mn > mo).
            if p_s < cur_s:
                # left-side neighbour -> bounds how far left we can go
                if p_e - mo > s_min:
                    s_min = p_e - mo
            else:
                # right-side neighbour -> bounds how far right we can go
                if p_s + mo < e_max:
                    e_max = p_s + mo

        max_w = e_max - s_min
        new_w = min(target_w, max_w, mx)
        if new_w <= cur_w:
            continue

        # Keep the Pass-1 centre; only widen symmetrically.
        centre = (cur_s + cur_e) / 2.0
        ideal_s = int(round(centre - new_w / 2.0))
        new_s = max(s_min, min(e_max - new_w, ideal_s))
        new_e = new_s + new_w
        segments[i] = (new_s, new_e)

    # ------------------------------------------------------------------
    # Write back.
    # ------------------------------------------------------------------
    out = list(mapped)
    for i, val in segments.items():
        tc, ms, me, _os, _oe, sc = mapped[i]
        if val is None:
            out[i] = (tc, ms, me, -1, -1, sc)
        else:
            out[i] = (tc, ms, me, int(val[0]), int(val[1]), sc)
    return out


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


def fill_null_gaps(mapped, T_orig):
    """Post-pass: eliminate uncovered (null) frames on the timeline.

    Runs AFTER ``enforce_overlap_and_bounds`` /
    ``enforce_word_frame_bounds``. The upstream packing honours
    ``--max_word_frames`` as a per-segment width ceiling; this pass
    intentionally **lifts that cap** so that every original frame ends
    up inside exactly one segment, at the cost of letting individual
    segments grow wider than ``max_word_frames`` when there is no other
    way to consume a null gap.

    Strategy:
      * Segments with ``orig_start < 0`` are passed through unchanged.
      * The first (by start) placed segment is stretched leftward to
        frame 0; the last is stretched rightward to ``T_orig``.
      * Between adjacent placed segments with a gap ``[a, b)`` (``a``
        is the left segment's end, ``b`` the right segment's start),
        both segments are extended to the midpoint
        ``mid = (a + b) // 2`` — they meet edge-to-edge without
        introducing any new overlap.
      * Gaps of zero width or already-overlapping neighbours are
        skipped.

    After this pass the union of ``[orig_start, orig_end)`` over valid
    segments covers ``[0, T_orig)`` and ``null_ratio = 0`` on the
    resulting timeline. Segments remain ordered; score / token_col /
    downsampled indices are untouched.

    Input / Output: list of ``(tok_col, ms, me, orig_start, orig_end,
    score)`` tuples.
    """
    if not mapped:
        return list(mapped)
    T = int(T_orig)
    result = list(mapped)
    valid = sorted(
        (i for i, t in enumerate(result) if t[3] >= 0 and t[4] > t[3]),
        key=lambda i: result[i][3],
    )
    if not valid:
        return result

    def _set_start(i, new_s):
        t = result[i]
        result[i] = (t[0], t[1], t[2], int(new_s), t[4], t[5])

    def _set_end(i, new_e):
        t = result[i]
        result[i] = (t[0], t[1], t[2], t[3], int(new_e), t[5])

    # Leading boundary: extend first segment's start to 0.
    first = valid[0]
    if result[first][3] > 0:
        _set_start(first, 0)

    # Inter-gaps: each pair of adjacent segments meets at the midpoint.
    for k in range(len(valid) - 1):
        i = valid[k]
        j = valid[k + 1]
        a = result[i][4]  # left segment's end
        b = result[j][3]  # right segment's start
        if a >= b:
            # already touching or overlapping (max_overlap honoured
            # upstream); nothing to fill.
            continue
        mid = (a + b) // 2
        _set_end(i, mid)
        _set_start(j, mid)

    # Trailing boundary: extend last segment's end to T_orig.
    last = valid[-1]
    if result[last][4] < T:
        _set_end(last, T)

    return result


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(
        description="Segment videos via greedy OT alignment"
    )
    parser.add_argument("--ckpt", type=str, required=True, help="Path to checkpoint")
    parser.add_argument(
        "--config", type=str, default="configs/how2sign_contrastive.yaml"
    )
    parser.add_argument(
        "--mode", type=str, default="val", choices=["train", "val", "test"]
    )
    parser.add_argument("--num_samples", type=int, default=0, help="0 = all samples")
    parser.add_argument(
        "--sample_indices",
        type=str,
        default=None,
        help="Comma-separated sample indices (overrides num_samples)",
    )
    parser.add_argument("--output_dir", type=str, default="outputs/segmentation")
    parser.add_argument(
        "--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument(
        "--decode_policy",
        choices=("preserve_null", "fill_all"),
        default="preserve_null",
        help="Decoding policy (default: preserve_null)",
    )
    parser.add_argument(
        "--word_confidence_threshold",
        type=float,
        default=0.0,
        help=("preserve_null: minimum frame-level probability required for a word"),
    )
    parser.add_argument(
        "--word_null_margin",
        type=float,
        default=0.0,
        help="preserve_null: word probability must exceed NULL by this margin",
    )
    parser.add_argument(
        "--min_word_segment_frames",
        type=int,
        default=3,
        help=(
            "preserve_null: word runs shorter than this many original frames "
            "become NULL (default: 3)"
        ),
    )
    parser.add_argument(
        "--min_word_frames",
        type=int,
        default=12,
        help="Target (soft) minimum original-frame count "
        "per word segment. Strictly enforced unless "
        "--min_word_frames_fallback is supplied. Set 0 "
        "to disable.",
    )
    parser.add_argument(
        "--min_word_frames_fallback",
        type=int,
        default=10,
        help="Hard floor for the min-frame constraint. "
        "Pass 1 places every segment at exactly this "
        "width (guaranteeing feasibility); Pass 2 "
        "then grows each segment toward "
        "--min_word_frames or the OT-preferred "
        "width, whichever is larger. Segments whose "
        "neighbours leave no room stay at this "
        "width. Set equal to --min_word_frames to "
        "disable (strict hard-min regime).",
    )
    parser.add_argument(
        "--max_word_frames",
        type=int,
        default=50,
        help="Maximum original-frame count per word segment. "
        "Strictly enforced: every placed segment has "
        "width <= this value. Set 0 to disable.",
    )
    parser.add_argument(
        "--max_overlap_frames",
        type=int,
        default=2,
        help="Maximum pairwise original-frame overlap "
        "between any two per-word segments in the same "
        "sentence. Placement order is descending score, "
        "so lower-priority segments are repositioned to "
        "overlap each already-placed segment by at most "
        "this many frames. Set to a negative value to "
        "disable this post-process and fall back to "
        "enforce_word_frame_bounds (which allows "
        "overlap).",
    )
    args = parser.parse_args()
    if not 0.0 <= args.word_confidence_threshold <= 1.0:
        parser.error("--word_confidence_threshold must be in [0, 1]")
    if args.word_null_margin < 0.0:
        parser.error("--word_null_margin must be non-negative")
    if args.min_word_segment_frames < 1:
        parser.error("--min_word_segment_frames must be at least 1")

    # Resolve paths relative to project root
    ckpt_path = (
        str(PROJECT_ROOT / args.ckpt) if not os.path.isabs(args.ckpt) else args.ckpt
    )
    config_path = (
        str(PROJECT_ROOT / args.config)
        if not os.path.isabs(args.config)
        else args.config
    )

    config = load_config(config_path)
    device = torch.device(args.device)

    print(f"Config:     {config_path}")
    print(f"Checkpoint: {ckpt_path}")
    print(f"Device:     {device}")
    print(f"Decoder:    {args.decode_policy}")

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
    roi_missing_frame_policy = ds_params.get("roi_missing_frame_policy", "nearest")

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
    output_dir = (
        str(PROJECT_ROOT / args.output_dir)
        if not os.path.isabs(args.output_dir)
        else args.output_dir
    )
    os.makedirs(output_dir, exist_ok=True)

    # ---- Process samples ----
    all_results = []

    json_path = os.path.join(output_dir, "segmentation_log.json")

    def _flush_json():
        # Incremental save so a mid-run crash does not discard all work.
        tmp = json_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(all_results, f, ensure_ascii=False, indent=2)
        os.replace(tmp, json_path)

    for n_done, idx in enumerate(indices, 1):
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

        # Skip samples with empty/degenerate features (e.g. 0-frame clips),
        # which would otherwise crash spatio_proj with a (1x0 @ 2048x768) matmul.
        if T_orig == 0:
            print("  SKIP: 0 frames")
            continue

        # Run alignment pipeline
        try:
            result = run_alignment_for_sample(
                model=model,
                pixel_value=pixel_value,
                text=text,
                device=device,
                max_frame_len=max_frame_len,
            )
        except Exception as e:
            print(f"  SKIP: alignment failed ({type(e).__name__}: {e})")
            continue

        tokens = result["tokens"]
        all_labels = ["[NULL]"] + tokens  # length K
        content_mask = result["content_mask"]  # [K]
        content_indices = np.where(content_mask)[0]
        content_labels = [all_labels[i] for i in content_indices]

        A = result["alignment"][0].numpy()  # [M, K]
        W = result["attn_weights"]
        W_np = W[0].numpy() if W is not None else None  # [M, T_inferred]
        inferred_frame_count = int(result["num_orig_frames"])
        source_frame_count = int(T_orig)

        if source_frame_count > inferred_frame_count:
            print(
                f"  WARNING: model inferred only the first {inferred_frame_count} "
                f"of {source_frame_count} source frames"
            )

        if args.decode_policy == "preserve_null":
            frame_prob = result["frame_token_prob"]
            if frame_prob is None:
                raise RuntimeError(
                    "preserve_null requires frame_token_prob/attention pooling"
                )
            decoded_segments, decoded_null_ratio = decode_preserve_null(
                frame_prob[0].numpy(),
                content_mask,
                word_confidence_threshold=args.word_confidence_threshold,
                word_null_margin=args.word_null_margin,
                min_word_segment_frames=args.min_word_segment_frames,
            )
            seg_records = []
            for segment in decoded_segments:
                token_col = int(segment["token_col"])
                label = (
                    all_labels[token_col]
                    if 0 <= token_col < len(all_labels)
                    else f"?{token_col}"
                )
                record_segment = dict(segment)
                record_segment["token"] = label
                record_segment["score"] = round(float(segment["score"]), 4)
                seg_records.append(record_segment)
        else:
            # Legacy decoder: exclude NULL, force one interval per word, then
            # consume every gap. Use inferred-frame bounds so an unseen tail is
            # never assigned to a word after max_frame_len truncation.
            segments = greedy_segment_downsampled(A, content_mask)
            if W_np is not None:
                mapped = map_segments_to_original(segments, W_np)
            else:
                mapped = [(tc, ms, me, -1, -1, sc) for tc, ms, me, sc in segments]
            if args.max_overlap_frames is not None and args.max_overlap_frames >= 0:
                mapped = enforce_overlap_and_bounds(
                    mapped,
                    inferred_frame_count,
                    min_frames=args.min_word_frames,
                    max_frames=args.max_word_frames,
                    max_overlap=args.max_overlap_frames,
                    min_frames_fallback=args.min_word_frames_fallback,
                )
            else:
                mapped = enforce_word_frame_bounds(
                    mapped,
                    inferred_frame_count,
                    min_frames=args.min_word_frames,
                    max_frames=args.max_word_frames,
                )
            mapped = fill_null_gaps(mapped, inferred_frame_count)
            seg_records = []
            for tok_col, ms, me, os_, oe, score in mapped:
                label = (
                    all_labels[tok_col]
                    if 0 <= tok_col < len(all_labels)
                    else f"?{tok_col}"
                )
                seg_records.append(
                    {
                        "token": label,
                        "token_col": int(tok_col),
                        "ds_start": int(ms),
                        "ds_end": int(me),
                        "orig_start": int(os_),
                        "orig_end": int(oe),
                        "score": round(score, 4),
                        "is_null": False,
                    }
                )
            covered = np.zeros(inferred_frame_count, dtype=bool)
            for segment in seg_records:
                start = max(0, int(segment["orig_start"]))
                end = min(inferred_frame_count, int(segment["orig_end"]))
                if end > start:
                    covered[start:end] = True
            decoded_null_ratio = float(1.0 - covered.mean())

        assigned_content_cols = {
            int(segment["token_col"])
            for segment in seg_records
            if not segment.get("is_null") and int(segment["orig_start"]) >= 0
        }
        unaligned_tokens = [
            all_labels[token_col]
            for token_col in content_indices
            if int(token_col) not in assigned_content_cols
        ]

        if args.decode_policy == "preserve_null":
            decoder_params = {
                "word_confidence_threshold": args.word_confidence_threshold,
                "word_null_margin": args.word_null_margin,
                "min_word_segment_frames": args.min_word_segment_frames,
            }
        else:
            decoder_params = {
                "min_word_frames": args.min_word_frames,
                "min_word_frames_fallback": args.min_word_frames_fallback,
                "max_word_frames": args.max_word_frames,
                "max_overlap_frames": args.max_overlap_frames,
            }

        model_null_ratio = round(float(result["null_ratio"]), 4)
        record = {
            "index": idx,
            "fileid": file_id,
            "text": text,
            "content_tokens": content_labels,
            "decode_policy": args.decode_policy,
            "decoder_params": decoder_params,
            "num_source_frames": source_frame_count,
            # Backward-compatible name: this is the number of frames that
            # actually entered the model, not necessarily the source length.
            "num_orig_frames": inferred_frame_count,
            "num_inferred_frames": inferred_frame_count,
            "num_downsampled": int(result["num_downsampled"]),
            "null_ratio": model_null_ratio,
            "model_null_ratio": model_null_ratio,
            "decoded_null_ratio": round(float(decoded_null_ratio), 4),
            "unaligned_tokens": unaligned_tokens,
            "segments": seg_records,
        }
        all_results.append(record)

        # Periodic incremental save (every 500 processed samples).
        if n_done % 500 == 0:
            _flush_json()
            print(f"  [checkpoint] saved {len(all_results)} records -> {json_path}")

        # Print compact summary
        print(f"  tokens ({len(content_labels)}): {' | '.join(content_labels)}")
        print(
            f"  decoder: {args.decode_policy}, model NULL: {model_null_ratio:.4f}, "
            f"decoded NULL: {decoded_null_ratio:.4f}"
        )
        print(
            f"  downsampled frames: {result['num_downsampled']},  segments: {len(seg_records)}"
        )
        if unaligned_tokens:
            print(f"  unaligned tokens: {' | '.join(unaligned_tokens)}")
        for s in seg_records:
            ds_str = (
                f"[{s['ds_start']:3d},{s['ds_end']:3d})"
                if s["ds_start"] >= 0
                else "  [N/A] "
            )
            orig_str = (
                f"[{s['orig_start']:4d},{s['orig_end']:4d})"
                if s["orig_start"] >= 0
                else "  [N/A]  "
            )
            print(
                f"    {s['token']:20s}  ds={ds_str}  orig={orig_str}  score={s['score']:.4f}"
            )

    # ---- Save JSON log ----
    _flush_json()
    print(f"\nJSON log: {json_path}")

    # ---- Save human-readable text log ----
    txt_path = os.path.join(output_dir, "segmentation_log.txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        f.write(f"Segmentation Log  {ts}\n")
        f.write(f"Checkpoint: {ckpt_path}\n")
        f.write(f"Config:     {config_path}\n")
        f.write(f"Mode:       {args.mode}\n")
        f.write(f"Decoder:    {args.decode_policy}\n")
        f.write(f"Samples:    {len(all_results)}\n")
        f.write(f"{'=' * 80}\n\n")

        for r in all_results:
            f.write(f"[{r['index']}] {r['fileid']}\n")
            f.write(f"  Text: {r['text']}\n")
            f.write(f"  Content tokens: {' | '.join(r['content_tokens'])}\n")
            f.write(
                f"  Frames: inferred={r['num_inferred_frames']} "
                f"source={r['num_source_frames']} "
                f"downsampled={r['num_downsampled']}\n"
            )
            f.write(
                f"  NULL ratio: model={r['model_null_ratio']} "
                f"decoded={r['decoded_null_ratio']}\n"
            )
            if r["unaligned_tokens"]:
                f.write(f"  Unaligned: {' | '.join(r['unaligned_tokens'])}\n")
            f.write(f"  Segments ({len(r['segments'])}):\n")
            for s in r["segments"]:
                ds_str = (
                    f"[{s['ds_start']:3d},{s['ds_end']:3d})"
                    if s["ds_start"] >= 0
                    else "[N/A]"
                )
                orig_str = (
                    f"[{s['orig_start']:4d},{s['orig_end']:4d})"
                    if s["orig_start"] >= 0
                    else "[N/A]"
                )
                f.write(
                    f"    {s['token']:20s}  orig={orig_str}  ds={ds_str}  score={s['score']:.4f}\n"
                )
            f.write("\n")

    print(f"Text log:  {txt_path}")
    print(f"\nDone. Processed {len(all_results)} samples.")


if __name__ == "__main__":
    main()
