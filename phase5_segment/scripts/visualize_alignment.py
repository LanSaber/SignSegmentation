#!/usr/bin/env python3
"""
Visualize frame-to-token alignment using a trained SpaMo checkpoint.

Pipeline:
  1. Load model from checkpoint (with AttentionTemporalConv + LocalAlignmentModule)
  2. Load pseudo-gloss annotations (val set) as ground-truth text
  3. For each sample:
     a. Load spatial features → project → AttentionTemporalConv (with return_attn)
     b. fusion_proj → get visual_outputs [B, M, D]
     c. Tokenize pseudo-gloss → get text embeddings
     d. Compute OT alignment via LocalAlignmentModule → alignment [B, M, K]
        (K = U+1, column 0 = NULL)
     e. Chain attn_weights [B, M, T_orig] with alignment [B, M, K]
        → frame_token_prob [B, T_orig, K]
     f. Visualize the heatmap: x-axis = tokens, y-axis = original frames

Usage:
  python scripts/visualize_alignment.py \
      --ckpt logs/2026-01-28T12-13-09_how2sign_contrastive/checkpoints/best_bleu4-epoch=00123-step=0322152-bleu4=19.83.ckpt \
      --config configs/how2sign_contrastive.yaml \
      --num_samples 5 \
      --output_dir outputs/alignment_vis
"""

import os
import sys
import math
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from spamo.tconv import compute_frame_to_token_alignment
from dataset.roi_features import feature_extensions, load_feature_sequence


def load_config(config_path: str) -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def build_model(config: dict, checkpoint_path: str, device: torch.device):
    """Instantiate the model from config and load checkpoint weights.

    During training, t5_slt_*.on_train_epoch_start anneals
    local_align_module.eps from local_align_eps (init, e.g. 0.1) down to
    local_align_eps_end (e.g. 0.06). That hook never fires at inference,
    and self.eps is a plain attribute (not a buffer), so ckpt restore
    leaves it at the init value. Without this override, every inference
    path runs Sinkhorn at the wrong eps, blurring the alignment the model
    actually trained against (dom_word_share inflates ~10-15pp, conc
    deflates ~30-40%). Override here so any caller of build_model gets
    the trained-end eps automatically when local_align_eps_end is set.
    """
    import importlib
    target = config["model"]["target"]
    module_path, cls_name = target.rsplit(".", 1)
    mod = importlib.import_module(module_path)
    ModelClass = getattr(mod, cls_name)

    model_params = config["model"]["params"]
    model = ModelClass(**model_params)
    model.load_pretrained_weights(checkpoint_path)
    model = model.to(device)
    model.eval()

    eps_end = model_params.get("local_align_eps_end")
    if eps_end is not None and hasattr(model, "local_align_module"):
        prev = float(model.local_align_module.eps)
        if abs(prev - float(eps_end)) > 1e-9:
            model.local_align_module.eps = float(eps_end)
            print(f"[build_model] OT eps override (training anneal): "
                  f"{prev} -> {eps_end}")
    return model


def load_annotations(anno_root: str, mode: str = "val"):
    """Load annotation data (pseudo-gloss).

    Supports both annotation formats used in this repo:

    - How2Sign: ``<anno_root>/{mode}_info_ml.npy`` (preferred) or
      ``{mode}_info.npy``. Each entry is a dict with at least ``fileid``,
      ``text``, ``start``, ``end``, ``video_name``; ``text`` holds
      pseudo-gloss when Step 1 was run with ``--pseudo_gloss_json``.

    - OpenASL: ``<anno_root>/openasl-v1.0-{mode}.tsv``. Each row is
      normalised to the How2Sign-style dict schema: ``fileid`` ← ``vid``,
      ``text`` ← ``tokenized-text`` (pseudo-gloss, enforced by
      generate_openasl_labels.py), ``original_text`` ← ``raw-text``.
    """
    anno_root = Path(anno_root)

    # --- How2Sign-style .npy ---
    npy_candidates = [
        anno_root / f"{mode}_info_ml.npy",
        anno_root / f"{mode}_info.npy",
    ]
    for cand in npy_candidates:
        if cand.exists():
            raw = np.load(cand, allow_pickle=True)
            if isinstance(raw, np.ndarray) and raw.shape == () and raw.dtype == object:
                raw = raw.item()
            if isinstance(raw, dict):
                keys = sorted(
                    [int(k) for k in raw.keys() if str(k) != "prefix"]
                )
                return [raw[k] for k in keys]
            if isinstance(raw, np.ndarray):
                return raw.tolist()

    # --- OpenASL-style .tsv ---
    tsv_candidates = [
        anno_root / f"openasl-v1.0-{mode}.tsv",
    ]
    for cand in tsv_candidates:
        if cand.exists():
            import pandas as pd
            df = pd.read_csv(cand, sep="\t", low_memory=False)
            if "tokenized-text" not in df.columns:
                raise KeyError(
                    f"OpenASL TSV at {cand} has no 'tokenized-text' column. "
                    f"Re-run scripts/preprocess/generate_openasl_labels.py "
                    f"with --pseudo_gloss_json to bake pseudo-gloss into the "
                    f"split TSVs. See README Step 0 / Step 1."
                )
            entries = []
            for row in df.to_dict("records"):
                tokenized = row.get("tokenized-text")
                if not isinstance(tokenized, str):
                    tokenized = ""
                raw_text = row.get("raw-text")
                if not isinstance(raw_text, str):
                    raw_text = tokenized
                entries.append({
                    "fileid": row.get("vid", ""),
                    "text": tokenized,
                    "original_text": raw_text,
                    "start": None,
                    "end": None,
                })
            return entries

    raise FileNotFoundError(
        f"No annotation file found in {anno_root} for mode '{mode}'. "
        f"Tried: {[str(c) for c in npy_candidates + tsv_candidates]}"
    )


def load_spatial_feature(
    feat_dir: Path,
    file_id: str,
    item: dict,
    postfix: str = "_s2wrapping",
    feature_format: str = "npy",
    roi_pooling: str = "mean",
    roi_missing_frame_policy: str = "nearest",
):
    """Load a single spatial feature file.

    Feature files follow the naming convention:
      {file_id}_{start}{postfix}.{npy,npz}   (with start time)
      {file_id}{postfix}.{npy,npz}           (without start time)
    """
    start = item.get("start")
    stems = []
    if start is not None:
        stems.append(f"{file_id}_{start}{postfix}")
    stems.append(f"{file_id}{postfix}")
    candidates = [
        feat_dir / f"{stem}{extension}"
        for stem in stems
        for extension in feature_extensions(feature_format)
    ]
    for path in candidates:
        if path.exists():
            array = load_feature_sequence(
                path,
                feature_format=feature_format,
                roi_pooling=roi_pooling,
                roi_missing_frame_policy=roi_missing_frame_policy,
            )
            return torch.from_numpy(array)
    raise FileNotFoundError(f"Spatial feature not found for {file_id}, tried: {candidates}")


def normalize_text(text: str) -> str:
    text = (text or "").strip()
    if text and not text.endswith("."):
        text = f"{text}."
    return text


# Punctuation / special tokens to exclude from alignment segmentation.
# These have no meaningful correspondence to sign language gestures.
#
# Works for BOTH token-level and word-level models:
# - Token-level: subword patterns like "▁.", "▁" match
# - Word-level: joined word labels like ".", "," match
#   (subword-specific patterns like "▁." are harmless dead entries)
_EXCLUDE_TOKENS = {
    # Punctuation (matches both token-level and word-level labels)
    ".", ",", "!", "?", ":", ";", "'",
    # Subword-specific (token-level only, harmless for word-level)
    "▁.", "▁,", "▁!", "▁?", "▁:", "▁;", "▁",
    # Special tokens (token-level only; word-level excludes these in mapping)
    "</s>", "<pad>", "<unk>",
}


def is_content_token(tok: str) -> bool:
    """Return True if the token/word carries content (not punctuation/EOS).

    Empty / whitespace-only labels are excluded too: they can show up in
    the word-level path when a stray sentencepiece '▁' (space marker) ends
    up as its own word, e.g. for inputs like 'cat 你好 mat' where the
    middle '▁' is left behind after the <unk> is dropped from the word.
    """
    if not tok or not tok.strip():
        return False
    return tok not in _EXCLUDE_TOKENS


def build_content_mask(tokens: list) -> np.ndarray:
    """Build a boolean mask over [NULL] + tokens.

    Returns:
        mask of shape [K] where K = 1 + len(tokens).
        mask[0] = False  (NULL column, always excluded)
        mask[k] = True   if tokens[k-1] is a content token
    """
    K = 1 + len(tokens)
    mask = np.zeros(K, dtype=bool)
    for i, tok in enumerate(tokens):
        mask[i + 1] = is_content_token(tok)
    return mask


def filter_alignment(prob: np.ndarray, content_mask: np.ndarray) -> np.ndarray:
    """Zero-out non-content columns and re-normalize each row.

    Args:
        prob: [T, K] alignment probability matrix
        content_mask: [K] boolean mask (True = keep)

    Returns:
        filtered: [T, K] with non-content columns zeroed, rows re-normalized
    """
    filtered = prob.copy()
    filtered[:, ~content_mask] = 0.0
    row_sums = filtered.sum(axis=-1, keepdims=True)
    row_sums = np.maximum(row_sums, 1e-8)
    filtered = filtered / row_sums
    return filtered


@torch.no_grad()
def run_alignment_for_sample(
    model,
    pixel_value: torch.Tensor,
    text: str,
    device: torch.device,
    max_frame_len: int = 512,
):
    """
    Run the full pipeline for a single sample and return alignment info.

    Returns:
        dict with:
            - alignment: [1, M, K] OT alignment matrix
            - attn_weights: [1, M, T_orig] attention pooling weights
            - frame_token_prob: [1, T_orig, K] frame-to-token alignment
            - tokens: list of token strings
            - text: pseudo-gloss text
            - num_orig_frames: T_orig
            - num_downsampled: M
    """
    # Truncate if needed
    T_orig = pixel_value.shape[0]
    if T_orig > max_frame_len:
        pixel_value = pixel_value[:max_frame_len]
        T_orig = max_frame_len

    # Project spatial features: [1, T, 2048] -> [1, T, 768]
    pixel_value = pixel_value.unsqueeze(0).to(device)  # [1, T, 2048]
    spatial_outputs = model.spatio_proj(pixel_value)  # [1, T, 768]

    # Run AttentionTemporalConv with return_attn=True
    num_frames_tensor = torch.tensor([T_orig], device=device)
    conv_result = model.temporal_encoder(
        spatial_outputs.permute(0, 2, 1),  # [1, D, T]
        num_frames_tensor,
        return_attn=True,
    )

    visual_feat = conv_result["visual_feat"].permute(1, 0, 2)  # [1, M, D]
    feat_len = conv_result["feat_len"]  # [1]
    attn_weights = conv_result.get("attn_weights")  # [1, M, T_orig] or None

    M = visual_feat.shape[1]

    # Create visual mask
    visual_mask = torch.ones(1, M, device=device)

    # Fusion projection: [1, M, 768] -> [1, M, D_t5]
    visual_outputs = model.fusion_proj(visual_feat)  # [1, M, D_t5]

    # Tokenize pseudo-gloss text
    output_tokens = model.t5_tokenizer(
        [text.lower()],
        padding="longest",
        return_tensors="pt",
    ).to(device)

    # Get text embeddings
    text_seq = model.t5_model.encoder.embed_tokens(output_tokens.input_ids)  # [1, U, D_t5]
    text_mask = output_tokens.attention_mask  # [1, U]

    # Decode token strings (always at subword level for display)
    token_ids = output_tokens.input_ids[0].cpu().tolist()
    tokens_raw = model.t5_tokenizer.convert_ids_to_tokens(token_ids)

    # Check if model is _word variant (has word_agg_query)
    is_word_model = hasattr(model, 'word_agg_query')

    if is_word_model:
        from spamo.t5_slt_null_noglobal_order_windownomean_contrastive_padding_word import (
            compute_token_to_word_mapping, aggregate_to_word_features,
        )
        word_ids, num_words = compute_token_to_word_mapping(
            model.t5_tokenizer, output_tokens.input_ids
        )
        word_seq, word_mask = aggregate_to_word_features(
            text_seq, word_ids, num_words, query=model.word_agg_query
        )
        # OT alignment at word level
        _, local_info = model.local_align_module(
            sign_seq=visual_outputs,
            text_seq=word_seq,
            sign_mask=visual_mask,
            text_mask=word_mask.float(),
        )
        alignment = local_info["alignment"]  # [1, M, W+1]

        # Build word-level token labels by joining subwords per word
        W = num_words[0].item()
        word_labels = []
        for w in range(W):
            mask_w = (word_ids[0] == w)
            subtokens = [tokens_raw[u] for u in range(len(tokens_raw)) if u < len(word_ids[0]) and mask_w[u]]
            word_str = "".join(t.replace("▁", "") for t in subtokens)
            word_labels.append(word_str)
        tokens = word_labels  # Use word labels for display
    else:
        # Single variant: OT alignment at subword token level
        from spamo.t5_slt_null_noglobal_order_windownomean_contrastive_padding_single import (
            compute_token_to_word_mapping,
        )
        from spamo.ot_sinkhorn_null_noglobal_order_windownomean_contrastive_padding_single import (
            convert_alignment_to_word_level,
        )
        _, local_info = model.local_align_module(
            sign_seq=visual_outputs,
            text_seq=text_seq,
            sign_mask=visual_mask,
            text_mask=text_mask.float(),
        )
        # Convert token-level alignment → word-level (same as training)
        word_ids, num_words = compute_token_to_word_mapping(
            model.t5_tokenizer, output_tokens.input_ids
        )
        alignment = convert_alignment_to_word_level(
            local_info["alignment"], word_ids, num_words
        )  # [1, M, W+1]

        # Build word-level labels by joining subwords per word
        W = num_words[0].item()
        word_labels = []
        for w in range(W):
            mask_w = (word_ids[0] == w)
            subtokens = [tokens_raw[u] for u in range(len(tokens_raw)) if u < len(word_ids[0]) and mask_w[u]]
            word_str = "".join(t.replace("▁", "") for t in subtokens)
            word_labels.append(word_str)
        tokens = word_labels

    # Chain attention weights with alignment to get frame-level alignment
    if attn_weights is not None:
        frame_alignment = compute_frame_to_token_alignment(
            attn_weights=attn_weights,
            alignment_matrix=alignment,
            text_mask=None,
        )
        frame_token_prob = frame_alignment["frame_token_prob"]  # [1, T_orig, K]
    else:
        # Without attn_weights, we can only show downsampled-level alignment
        frame_token_prob = None

    # Build content mask: exclude NULL, punctuation, </s>
    content_mask = build_content_mask(tokens)
    content_token_labels = ["[NULL]"] + tokens
    content_indices = [i for i in range(len(content_token_labels)) if content_mask[i]]
    excluded_indices = [i for i in range(len(content_token_labels)) if not content_mask[i]]
    excluded_names = [content_token_labels[i] for i in excluded_indices]

    return {
        "alignment": alignment.cpu(),  # [1, M, K]
        "attn_weights": attn_weights.cpu() if attn_weights is not None else None,
        "frame_token_prob": frame_token_prob.cpu() if frame_token_prob is not None else None,
        "tokens": tokens,
        "text": text,
        "num_orig_frames": T_orig,
        "num_downsampled": M,
        "null_ratio": local_info["null_ratio"],
        "null_bias": local_info["null_bias"],
        "content_mask": content_mask,  # [K] bool, True = content token
        "excluded_names": excluded_names,
    }


def visualize_alignment_heatmap(
    result: dict,
    sample_idx: int,
    output_dir: str,
    file_id: str,
):
    """
    Generate and save heatmap visualizations.

    Uses content_mask to exclude [NULL], punctuation, and </s> from
    segmentation and filtered heatmaps.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.colors as mcolors

    os.makedirs(output_dir, exist_ok=True)

    tokens = result["tokens"]
    all_labels = ["[NULL]"] + tokens  # length K
    content_mask = result["content_mask"]  # [K] bool
    content_indices = np.where(content_mask)[0]
    content_labels = [all_labels[i] for i in content_indices]
    K_content = len(content_indices)

    # ---- Figure 1: Filtered downsampled alignment (content tokens only) ----
    A_raw = result["alignment"][0].numpy()  # [M, K]
    A_filt = filter_alignment(A_raw, content_mask)  # [M, K] re-normalized
    A_content = A_filt[:, content_indices]  # [M, K_content]
    M = A_content.shape[0]

    fig, ax = plt.subplots(figsize=(max(12, K_content * 0.8), max(6, M * 0.08)))
    im = ax.imshow(A_content, aspect="auto", cmap="YlOrRd", interpolation="nearest")
    ax.set_xlabel("Token (content only)", fontsize=12)
    ax.set_ylabel("Downsampled Frame Index", fontsize=12)
    ax.set_title(
        f"OT Alignment (content tokens only)\n"
        f"[{file_id}]  M={M}, tokens={K_content}  "
        f"excluded: {', '.join(result['excluded_names'])}",
        fontsize=9,
    )
    plt.colorbar(im, ax=ax, label="Probability")
    if K_content <= 40:
        ax.set_xticks(range(K_content))
        ax.set_xticklabels(content_labels, rotation=60, ha="right", fontsize=9)
    plt.tight_layout()
    save_path = os.path.join(output_dir, f"sample_{sample_idx:03d}_{file_id}_downsampled.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")

    # ---- Figure 2 + 3: Filtered original-frame alignment + segmentation ----
    if result["frame_token_prob"] is not None:
        P_raw = result["frame_token_prob"][0].numpy()  # [T_orig, K]
        P_filt = filter_alignment(P_raw, content_mask)
        P_content = P_filt[:, content_indices]  # [T_orig, K_content]
        T_orig = P_content.shape[0]

        # Figure 2: heatmap
        fig, ax = plt.subplots(figsize=(max(12, K_content * 0.8), max(8, T_orig * 0.025)))
        im = ax.imshow(P_content, aspect="auto", cmap="YlOrRd", interpolation="nearest")
        ax.set_xlabel("Token (content only)", fontsize=12)
        ax.set_ylabel("Original Frame Index", fontsize=12)
        ax.set_title(
            f"Frame-to-Token Alignment (content tokens, original resolution)\n"
            f"[{file_id}]  T={T_orig}, tokens={K_content}",
            fontsize=10,
        )
        plt.colorbar(im, ax=ax, label="Probability")
        if K_content <= 40:
            ax.set_xticks(range(K_content))
            ax.set_xticklabels(content_labels, rotation=60, ha="right", fontsize=9)
        plt.tight_layout()
        save_path = os.path.join(output_dir, f"sample_{sample_idx:03d}_{file_id}_original.png")
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  Saved: {save_path}")

        # Figure 3: segmentation (argmax over content tokens only)
        # Map back: assignments in content_indices space → original token index
        assignments_local = P_content.argmax(axis=-1)  # [T_orig], in [0, K_content-1]
        assignments_global = np.array([content_indices[a] for a in assignments_local])

        # Build segments
        segments = []
        current_tok = assignments_global[0]
        seg_start = 0
        for t in range(1, T_orig):
            if assignments_global[t] != current_tok:
                segments.append((seg_start, t, current_tok))
                seg_start = t
                current_tok = assignments_global[t]
        segments.append((seg_start, T_orig, current_tok))

        # Color map: assign unique color per content token
        cmap = plt.colormaps.get_cmap("tab20")
        # Map content index → color
        tok_color = {}
        for ci, gi in enumerate(content_indices):
            tok_color[gi] = cmap(ci % 20)

        fig, axes = plt.subplots(
            2, 1, figsize=(max(14, T_orig * 0.04), 8),
            gridspec_kw={"height_ratios": [1, 3]},
        )

        # Top: segmentation bar
        ax_seg = axes[0]
        for t in range(T_orig):
            ax_seg.axvspan(t, t + 1, color=tok_color.get(assignments_global[t], "gray"), alpha=0.8)
        ax_seg.set_xlim(0, T_orig)
        ax_seg.set_yticks([])
        ax_seg.set_xlabel("Frame", fontsize=10)
        ax_seg.set_title(
            f"Temporal Segmentation (content tokens only, {len(segments)} segments)\n[{file_id}]",
            fontsize=10,
        )
        for seg_s, seg_e, tok_id in segments:
            mid = (seg_s + seg_e) / 2
            label = all_labels[tok_id] if tok_id < len(all_labels) else f"T{tok_id}"
            if seg_e - seg_s > T_orig * 0.015:
                ax_seg.text(mid, 0.5, label, ha="center", va="center", fontsize=7, rotation=90)

        # Bottom: heatmap (transposed, content only)
        ax_heat = axes[1]
        im = ax_heat.imshow(P_content.T, aspect="auto", cmap="YlOrRd", interpolation="nearest")
        ax_heat.set_xlabel("Original Frame Index", fontsize=10)
        ax_heat.set_ylabel("Token", fontsize=10)
        if K_content <= 40:
            ax_heat.set_yticks(range(K_content))
            ax_heat.set_yticklabels(content_labels, fontsize=9)
        plt.colorbar(im, ax=ax_heat, label="Probability")
        plt.tight_layout()
        save_path = os.path.join(output_dir, f"sample_{sample_idx:03d}_{file_id}_segmentation.png")
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  Saved: {save_path}")

    # ---- Figure 4: Attention pooling weights [M x T_orig] ----
    if result["attn_weights"] is not None:
        W = result["attn_weights"][0].numpy()  # [M, T_orig]
        M_attn, T = W.shape

        fig, ax = plt.subplots(figsize=(max(14, T * 0.025), max(6, M_attn * 0.08)))
        im = ax.imshow(W, aspect="auto", cmap="Blues", interpolation="nearest")
        ax.set_xlabel("Original Frame Index", fontsize=12)
        ax.set_ylabel("Downsampled Frame Index", fontsize=12)
        ax.set_title(
            f"Attention Pooling Weights (AttentionTemporalConv)\n"
            f"[{file_id}]  M={M_attn}, T_orig={T}",
            fontsize=10,
        )
        plt.colorbar(im, ax=ax, label="Attention Weight")
        plt.tight_layout()
        save_path = os.path.join(output_dir, f"sample_{sample_idx:03d}_{file_id}_attn_pool.png")
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  Saved: {save_path}")


def print_segmentation_summary(result: dict, file_id: str):
    """Print a text summary of the segmentation (content tokens only)."""
    tokens = result["tokens"]
    all_labels = ["[NULL]"] + tokens
    content_mask = result["content_mask"]
    content_indices = np.where(content_mask)[0]
    content_labels = [all_labels[i] for i in content_indices]

    print(f"\n{'='*70}")
    print(f"Sample: {file_id}")
    print(f"Text (pseudo-gloss): {result['text']}")
    print(f"Content tokens: {' | '.join(content_labels)}")
    print(f"Excluded: {', '.join(result['excluded_names'])}")
    print(f"Original frames: {result['num_orig_frames']}, Downsampled: {result['num_downsampled']}")
    print(f"NULL ratio: {result['null_ratio']:.3f}, NULL bias: {result['null_bias']:.3f}")

    if result["frame_token_prob"] is not None:
        P_raw = result["frame_token_prob"][0].numpy()
        P_filt = filter_alignment(P_raw, content_mask)
        P_content = P_filt[:, content_indices]
        assignments_local = P_content.argmax(axis=-1)
        assignments_global = np.array([content_indices[a] for a in assignments_local])

        # Find segments
        segments = []
        current_tok = assignments_global[0]
        seg_start = 0
        for t in range(1, len(assignments_global)):
            if assignments_global[t] != current_tok:
                segments.append((seg_start, t, current_tok))
                seg_start = t
                current_tok = assignments_global[t]
        segments.append((seg_start, len(assignments_global), current_tok))

        print(f"\nSegments ({len(segments)} total):")
        for seg_start, seg_end, tok_id in segments:
            label = all_labels[tok_id] if tok_id < len(all_labels) else f"T{tok_id}"
            duration = seg_end - seg_start
            print(f"  Frames {seg_start:4d}-{seg_end:4d} ({duration:3d} frames) → {label}")


def main():
    parser = argparse.ArgumentParser(description="Visualize frame-to-token alignment")
    parser.add_argument(
        "--ckpt",
        type=str,
        default="logs/2026-01-28T12-13-09_how2sign_contrastive/checkpoints/"
                "best_bleu4-epoch=00123-step=0322152-bleu4=19.83.ckpt",
        help="Path to checkpoint",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/how2sign_contrastive.yaml",
        help="Path to config YAML",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="val",
        choices=["train", "val", "test"],
        help="Which split to use",
    )
    parser.add_argument("--num_samples", type=int, default=5, help="Number of samples to visualize")
    parser.add_argument("--sample_indices", type=str, default=None, help="Comma-separated sample indices (overrides num_samples)")
    parser.add_argument("--output_dir", type=str, default="outputs/alignment_vis", help="Output directory")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    # Resolve paths relative to project root
    ckpt_path = str(PROJECT_ROOT / args.ckpt) if not os.path.isabs(args.ckpt) else args.ckpt
    config_path = str(PROJECT_ROOT / args.config) if not os.path.isabs(args.config) else args.config

    print(f"Config: {config_path}")
    print(f"Checkpoint: {ckpt_path}")
    print(f"Device: {args.device}")

    # Load config
    config = load_config(config_path)

    # Load model
    device = torch.device(args.device)
    print("Loading model...")
    model = build_model(config, ckpt_path, device)
    print("Model loaded successfully.")

    # Extract dataset paths from config
    data_params = config["data"]["params"]
    mode_key = "validation" if args.mode == "val" else args.mode
    if mode_key == "train":
        ds_params = data_params["train"]["params"]
    elif mode_key == "validation":
        ds_params = data_params["validation"]["params"]
    else:
        ds_params = data_params["test"]["params"]

    anno_root = ds_params["anno_root"]
    feat_root = ds_params["feat_root"]
    spatial_postfix = ds_params.get("spatial_postfix", "_s2wrapping")
    feature_format = ds_params.get("feature_format", "npy")
    roi_pooling = ds_params.get("roi_pooling", "mean")
    roi_missing_frame_policy = ds_params.get(
        "roi_missing_frame_policy", "nearest"
    )

    # Load annotations
    annotations = load_annotations(anno_root, mode=args.mode)
    print(f"Loaded {len(annotations)} annotations for mode={args.mode}")

    # Determine feature directory (val -> dev mapping)
    feat_root_path = Path(feat_root)
    if args.mode == "val":
        dev_dir = feat_root_path / "dev"
        if dev_dir.exists():
            feat_dir = dev_dir
        else:
            feat_dir = feat_root_path / "val"
    else:
        feat_dir = feat_root_path / args.mode
    print(f"Feature directory: {feat_dir}")

    # Determine which samples to process
    if args.sample_indices:
        indices = [int(x.strip()) for x in args.sample_indices.split(",")]
    else:
        indices = list(range(min(args.num_samples, len(annotations))))

    max_frame_len = config["model"]["params"].get("max_frame_len", 512)

    print(f"\nProcessing {len(indices)} samples...")
    output_dir = str(PROJECT_ROOT / args.output_dir) if not os.path.isabs(args.output_dir) else args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    for idx in indices:
        item = annotations[idx]
        file_id = item.get("fileid") or item.get("id")
        text = normalize_text(item.get("text", ""))

        print(f"\n[{idx}] Processing: {file_id}")
        print(f"    Pseudo-gloss: {text}")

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
            print(f"    SKIP: {e}")
            continue

        print(f"    Spatial features shape: {pixel_value.shape}")

        # Run alignment
        result = run_alignment_for_sample(
            model=model,
            pixel_value=pixel_value,
            text=text,
            device=device,
            max_frame_len=max_frame_len,
        )

        # Print segmentation summary
        print_segmentation_summary(result, file_id)

        # Visualize
        visualize_alignment_heatmap(
            result=result,
            sample_idx=idx,
            output_dir=output_dir,
            file_id=file_id,
        )

    print(f"\nAll visualizations saved to: {output_dir}")


if __name__ == "__main__":
    main()
