#!/usr/bin/env python3
"""Run CTC forced alignment and emit Phase-5-compatible segmentation records."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from ctc_baseline.alignment import forced_alignment_or_even_fallback
from ctc_baseline.data import (
    DEFAULT_FEATURE_POSTFIX,
    DEFAULT_FEATURE_ROOT,
    DEFAULT_MANIFEST_ROOT,
    PhoenixGlossDataset,
    collate_alignment,
    load_vocab,
    minimum_ctc_timesteps,
)
from ctc_baseline.model import GlossCTCRecognizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--vocab", type=Path, default=None)
    parser.add_argument("--manifest-root", type=Path, default=None)
    parser.add_argument("--feature-root", type=Path, default=None)
    parser.add_argument("--feature-postfix", default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--splits", nargs="+", default=["val"])
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--min-segment-frames", type=int, default=4)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    return parser.parse_args()


def resolve_device(requested: str) -> torch.device:
    if requested == "cuda" or (requested == "auto" and torch.cuda.is_available()):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable")
        return torch.device("cuda")
    return torch.device("cpu")


def atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def inferred_path_defaults(
    checkpoint_path: Path,
    checkpoint: Dict[str, Any],
    args: argparse.Namespace,
) -> Dict[str, Any]:
    run_config = checkpoint.get("run_config", {})
    run_dir = checkpoint_path.resolve().parent.parent
    return {
        "vocab": args.vocab or run_dir / "gloss_vocab.json",
        "manifest_root": args.manifest_root
        or Path(run_config.get("manifest_root", DEFAULT_MANIFEST_ROOT)),
        "feature_root": args.feature_root
        or Path(run_config.get("feature_root", DEFAULT_FEATURE_ROOT)),
        "feature_postfix": args.feature_postfix
        or str(run_config.get("feature_postfix", DEFAULT_FEATURE_POSTFIX)),
        "output_dir": args.output_dir or run_dir / "alignments",
        "max_frames": (
            args.max_frames
            if args.max_frames is not None
            else int(run_config.get("max_frames", 0))
        ),
    }


def build_model(checkpoint: Dict[str, Any], device: torch.device) -> GlossCTCRecognizer:
    if checkpoint.get("format") != "signseg_ctc_baseline_v1":
        raise ValueError("Checkpoint is not a signseg CTC baseline v1 checkpoint")
    model = GlossCTCRecognizer(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(device).eval()
    return model


def fallback_reason(item: Dict[str, Any]) -> str:
    if item["oov"]:
        return "oov_gloss:" + ",".join(item["oov"])
    required = minimum_ctc_timesteps(item["labels"])
    if item["frame_length"] < required:
        return f"ctc_infeasible:frames={item['frame_length']},required={required}"
    return ""


def phase5_record(
    item: Dict[str, Any],
    result: Dict[str, Any],
    log_probabilities: np.ndarray,
    blank_id: int,
    min_segment_frames: int,
) -> Dict[str, Any]:
    tokens = item["tokens"]
    segments = []
    for index, (token, span, confidence) in enumerate(
        zip(tokens, result["segments"], result["confidence"])
    ):
        start, end = (int(span[0]), int(span[1]))
        segments.append(
            {
                "token": token,
                "token_col": index + 1,
                "ds_start": start,
                "ds_end": end,
                "orig_start": start,
                "orig_end": end,
                "score": round(float(confidence), 6),
                "is_null": False,
            }
        )
    blank_ratio = float(np.exp(log_probabilities[:, blank_id]).mean())
    return {
        "index": int(item["index"]),
        "fileid": item["name"],
        "text": item["gloss"],
        "content_tokens": tokens,
        "decode_policy": "ctc_forced_align_midpoint",
        "decoder_params": {"min_segment_frames": int(min_segment_frames)},
        "num_source_frames": int(item["source_frames"]),
        "num_orig_frames": int(item["frame_length"]),
        "num_inferred_frames": int(item["frame_length"]),
        "num_downsampled": int(item["frame_length"]),
        "null_ratio": round(blank_ratio, 6),
        "model_null_ratio": round(blank_ratio, 6),
        "decoded_null_ratio": 0.0,
        "unaligned_tokens": [],
        "fallback": bool(result["fallback"]),
        "fallback_reason": result["fallback_reason"],
        "alignment_score": result["alignment_score"],
        "core_frames": result["core_frames"],
        "peak_frames": result["peak_frames"],
        "fps": float(item["fps"]),
        "segments": segments,
    }


def alignment_record(
    item: Dict[str, Any], result: Dict[str, Any]
) -> Dict[str, Any]:
    return {
        "name": item["name"],
        "split": item["manifest_row"].get("source_split", ""),
        "num_frames": int(item["frame_length"]),
        "source_num_frames": int(item["source_frames"]),
        "glosses": item["tokens"],
        "label_ids": item["labels"],
        "segments": result["segments"],
        "confidence": result["confidence"],
        "core_frames": result["core_frames"],
        "peak_frames": result["peak_frames"],
        "fallback": bool(result["fallback"]),
        "fallback_reason": result["fallback_reason"],
        "split_method": "ctc_forced_align",
        "boundary_policy": "midpoint",
        "alignment_score": result["alignment_score"],
    }


@torch.no_grad()
def align_split(
    split: str,
    model: GlossCTCRecognizer,
    vocab: Dict[str, Any],
    defaults: Dict[str, Any],
    args: argparse.Namespace,
    device: torch.device,
) -> None:
    dataset = PhoenixGlossDataset(
        manifest_root=defaults["manifest_root"],
        feature_root=defaults["feature_root"],
        split=split,
        vocab=vocab,
        feature_postfix=defaults["feature_postfix"],
        max_frames=defaults["max_frames"],
        drop_oov=False,
        drop_infeasible=False,
        limit=args.limit,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_alignment,
        pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
    )
    output_dir = Path(defaults["output_dir"]) / split
    json_path = output_dir / "segmentation_log.json"
    jsonl_path = output_dir / "ctc_alignments.jsonl"
    phase5_rows: List[Dict[str, Any]] = []
    alignment_rows: List[Dict[str, Any]] = []
    blank_id = int(vocab["blank_id"])

    def flush() -> None:
        atomic_write_json(json_path, phase5_rows)
        atomic_write_jsonl(jsonl_path, alignment_rows)

    for batch in loader:
        features = batch["features"].to(device, non_blocking=True)
        lengths = batch["frame_lengths"]
        log_probabilities = model.log_probabilities(features, lengths).cpu().numpy()
        for batch_index, item in enumerate(batch["items"]):
            frame_count = int(lengths[batch_index].item())
            sample_logp = log_probabilities[batch_index, :frame_count]
            reason = fallback_reason(item)
            safe_labels = [label for label in item["labels"] if label >= 0]
            labels_for_alignment = safe_labels if not reason else item["labels"]
            result = forced_alignment_or_even_fallback(
                sample_logp,
                labels_for_alignment,
                blank_id=blank_id,
                min_segment_frames=args.min_segment_frames,
                fallback_reason=reason,
            )
            phase5_rows.append(
                phase5_record(
                    item,
                    result,
                    sample_logp,
                    blank_id,
                    args.min_segment_frames,
                )
            )
            alignment_rows.append(alignment_record(item, result))
            if len(phase5_rows) % 500 == 0:
                flush()
                print(f"[{split}] aligned {len(phase5_rows)}/{len(dataset)}", flush=True)
    flush()
    fallback_count = sum(bool(row["fallback"]) for row in alignment_rows)
    print(
        f"[{split}] wrote {len(phase5_rows)} records to {output_dir}; "
        f"fallbacks={fallback_count}",
        flush=True,
    )


def main() -> None:
    args = parse_args()
    checkpoint_path = args.checkpoint.resolve()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    defaults = inferred_path_defaults(checkpoint_path, checkpoint, args)
    vocab = load_vocab(defaults["vocab"])
    device = resolve_device(args.device)
    model = build_model(checkpoint, device)
    for split in args.splits:
        align_split(split, model, vocab, defaults, args, device)


if __name__ == "__main__":
    main()
