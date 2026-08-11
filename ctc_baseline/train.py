#!/usr/bin/env python3
"""Train the full-resolution PHOENIX rot6d CTC gloss baseline."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from ctc_baseline.data import (
    DEFAULT_FEATURE_POSTFIX,
    DEFAULT_FEATURE_ROOT,
    DEFAULT_MANIFEST_ROOT,
    PROJECT_ROOT,
    PhoenixGlossDataset,
    build_gloss_vocab,
    collate_ctc,
    load_vocab,
    save_vocab,
)
from ctc_baseline.model import GlossCTCRecognizer


DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "ctc_baseline" / "runs" / "phoenix_smplx_rot6d"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-root", type=Path, default=DEFAULT_MANIFEST_ROOT)
    parser.add_argument("--feature-root", type=Path, default=DEFAULT_FEATURE_ROOT)
    parser.add_argument("--feature-postfix", default=DEFAULT_FEATURE_POSTFIX)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--train-split", default="train")
    parser.add_argument("--val-split", default="val")
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--limit-train", type=int, default=0)
    parser.add_argument("--limit-val", type=int, default=0)

    parser.add_argument("--input-dim", type=int, default=256)
    parser.add_argument("--model-dim", type=int, default=256)
    parser.add_argument("--conv-layers", type=int, default=3)
    parser.add_argument("--conv-kernel", type=int, default=5)
    parser.add_argument("--lstm-hidden", type=int, default=256)
    parser.add_argument("--lstm-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.2)

    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=64, help="Per-rank batch size")
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1.0e-3)
    parser.add_argument("--weight-decay", type=float, default=1.0e-4)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--grad-clip", type=float, default=5.0)
    parser.add_argument("--precision", choices=["fp32", "bf16"], default="bf16")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--resume", type=Path, default=None)
    return parser.parse_args()


def distributed_environment() -> Dict[str, int]:
    world_size = int(os.environ.get("WORLD_SIZE", os.environ.get("SLURM_NTASKS", "1")))
    rank = int(os.environ.get("RANK", os.environ.get("SLURM_PROCID", "0")))
    local_rank = int(os.environ.get("LOCAL_RANK", os.environ.get("SLURM_LOCALID", "0")))
    return {"world_size": world_size, "rank": rank, "local_rank": local_rank}


def resolve_device(requested: str, local_rank: int) -> torch.device:
    use_cuda = requested == "cuda" or (requested == "auto" and torch.cuda.is_available())
    if use_cuda:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available")
        torch.cuda.set_device(local_rank)
        return torch.device("cuda", local_rank)
    return torch.device("cpu")


def setup_distributed(device: torch.device) -> Dict[str, Any]:
    info: Dict[str, Any] = distributed_environment()
    info["enabled"] = info["world_size"] > 1
    if info["enabled"]:
        backend = "nccl" if device.type == "cuda" else "gloo"
        dist.init_process_group(
            backend=backend,
            init_method="env://",
            rank=info["rank"],
            world_size=info["world_size"],
        )
        info["backend"] = backend
    else:
        info["backend"] = None
    info["is_main"] = info["rank"] == 0
    return info


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def edit_distance(reference: Sequence[int], hypothesis: Sequence[int]) -> int:
    previous = list(range(len(hypothesis) + 1))
    for row, ref_value in enumerate(reference, start=1):
        current = [row]
        for column, hyp_value in enumerate(hypothesis, start=1):
            substitution = previous[column - 1] + int(ref_value != hyp_value)
            current.append(
                min(previous[column] + 1, current[column - 1] + 1, substitution)
            )
        previous = current
    return previous[-1]


def greedy_decode(
    log_probabilities: torch.Tensor,
    lengths: torch.Tensor,
    blank_id: int,
) -> List[List[int]]:
    predictions = log_probabilities.argmax(dim=-1).detach().cpu().tolist()
    decoded: List[List[int]] = []
    for sequence, length in zip(predictions, lengths.tolist()):
        output: List[int] = []
        previous = None
        for raw_index in sequence[: int(length)]:
            index = int(raw_index)
            if index != blank_id and index != previous:
                output.append(index)
            previous = index
        decoded.append(output)
    return decoded


def autocast_context(device: torch.device, precision: str):
    if device.type == "cuda" and precision == "bf16":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


def reduce_totals(values: Sequence[float], device: torch.device) -> List[float]:
    tensor = torch.tensor(values, dtype=torch.float64, device=device)
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return tensor.detach().cpu().tolist()


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.CTCLoss,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    precision: str,
    grad_clip: float,
) -> float:
    model.train()
    total_loss = 0.0
    total_items = 0
    for batch in loader:
        features = batch["features"].to(device, non_blocking=True)
        targets = batch["targets"].to(device, non_blocking=True)
        frame_lengths = batch["frame_lengths"]
        target_lengths = batch["target_lengths"]

        optimizer.zero_grad(set_to_none=True)
        with autocast_context(device, precision):
            logits = model(features, frame_lengths)
        log_probabilities = torch.log_softmax(logits.float(), dim=-1)
        loss = criterion(
            log_probabilities.transpose(0, 1),
            targets,
            frame_lengths,
            target_lengths,
        )
        if not torch.isfinite(loss):
            raise FloatingPointError(
                "Non-finite CTC loss; check sequence feasibility and feature values"
            )
        loss.backward()
        if grad_clip > 0:
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        count = int(features.shape[0])
        total_loss += float(loss.detach().cpu()) * count
        total_items += count

    total_loss, total_items = reduce_totals([total_loss, total_items], device)
    return total_loss / max(1.0, total_items)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.CTCLoss,
    device: torch.device,
    precision: str,
    blank_id: int,
) -> Dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_items = 0
    total_edits = 0
    total_reference_tokens = 0
    for batch in loader:
        features = batch["features"].to(device, non_blocking=True)
        targets = batch["targets"].to(device, non_blocking=True)
        frame_lengths = batch["frame_lengths"]
        target_lengths = batch["target_lengths"]
        with autocast_context(device, precision):
            logits = model(features, frame_lengths)
        log_probabilities = torch.log_softmax(logits.float(), dim=-1)
        loss = criterion(
            log_probabilities.transpose(0, 1),
            targets,
            frame_lengths,
            target_lengths,
        )
        predictions = greedy_decode(log_probabilities, frame_lengths, blank_id)
        for reference, prediction in zip(batch["target_sequences"], predictions):
            total_edits += edit_distance(reference, prediction)
            total_reference_tokens += len(reference)

        count = int(features.shape[0])
        total_loss += float(loss.detach().cpu()) * count
        total_items += count

    total_loss, total_items, total_edits, total_reference_tokens = reduce_totals(
        [total_loss, total_items, total_edits, total_reference_tokens], device
    )
    return {
        "loss": total_loss / max(1.0, total_items),
        "wer": total_edits / max(1.0, total_reference_tokens),
        "reference_tokens": total_reference_tokens,
    }


def learning_rate_for_epoch(
    base_lr: float,
    epoch: int,
    epochs: int,
    warmup_epochs: int,
) -> float:
    one_based = epoch + 1
    if epochs <= 1:
        return base_lr
    if warmup_epochs > 0 and one_based <= warmup_epochs:
        return base_lr * one_based / warmup_epochs
    if epochs <= warmup_epochs:
        return base_lr
    progress = (one_based - warmup_epochs) / max(1, epochs - warmup_epochs)
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * progress))


def unwrap_model(model: nn.Module) -> GlossCTCRecognizer:
    return model.module if isinstance(model, DistributedDataParallel) else model


def atomic_torch_save(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        torch.save(payload, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path: Path, payload: Dict[str, Any]) -> None:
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


def append_metrics(path: Path, payload: Dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def checkpoint_payload(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    best_wer: float,
    run_config: Dict[str, Any],
    metrics: Dict[str, Any],
) -> Dict[str, Any]:
    return {
        "format": "signseg_ctc_baseline_v1",
        "epoch": int(epoch),
        "best_wer": float(best_wer),
        "model_state_dict": unwrap_model(model).state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "model_config": unwrap_model(model).config(),
        "run_config": run_config,
        "metrics": metrics,
    }


def serializable_run_config(
    args: argparse.Namespace,
    vocab_path: Path,
    train_summary: Dict[str, Any],
    val_summary: Dict[str, Any],
    world_size: int,
) -> Dict[str, Any]:
    return {
        "manifest_root": str(args.manifest_root.resolve()),
        "feature_root": str(args.feature_root.resolve()),
        "feature_postfix": args.feature_postfix,
        "vocab_path": str(vocab_path.resolve()),
        "train_split": args.train_split,
        "val_split": args.val_split,
        "max_frames": args.max_frames,
        "train_summary": train_summary,
        "val_summary": val_summary,
        "optimizer": {
            "epochs": args.epochs,
            "batch_size_per_rank": args.batch_size,
            "world_size": world_size,
            "effective_batch_size": args.batch_size * world_size,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "warmup_epochs": args.warmup_epochs,
            "grad_clip": args.grad_clip,
            "precision": args.precision,
        },
        "seed": args.seed,
    }


def main() -> None:
    args = parse_args()
    environment = distributed_environment()
    device = resolve_device(args.device, environment["local_rank"])
    distributed = setup_distributed(device)
    set_seed(args.seed + distributed["rank"])

    output_dir = args.output_dir.resolve()
    checkpoint_dir = output_dir / "checkpoints"
    last_path = checkpoint_dir / "last.pt"
    if last_path.exists() and args.resume is None:
        raise FileExistsError(
            f"{last_path} already exists; select a new --output-dir or pass --resume"
        )
    if distributed["is_main"]:
        output_dir.mkdir(parents=True, exist_ok=True)

    vocab_path = output_dir / "gloss_vocab.json"
    if distributed["is_main"] and not vocab_path.exists():
        save_vocab(vocab_path, build_gloss_vocab(args.manifest_root, args.train_split))
    if distributed["enabled"]:
        dist.barrier()
    vocab = load_vocab(vocab_path)

    train_dataset = PhoenixGlossDataset(
        manifest_root=args.manifest_root,
        feature_root=args.feature_root,
        split=args.train_split,
        vocab=vocab,
        feature_postfix=args.feature_postfix,
        max_frames=args.max_frames,
        drop_oov=True,
        drop_infeasible=True,
        limit=args.limit_train,
    )
    val_dataset = PhoenixGlossDataset(
        manifest_root=args.manifest_root,
        feature_root=args.feature_root,
        split=args.val_split,
        vocab=vocab,
        feature_postfix=args.feature_postfix,
        max_frames=args.max_frames,
        drop_oov=True,
        drop_infeasible=True,
        limit=args.limit_val,
    )
    if not train_dataset or not val_dataset:
        raise RuntimeError("Training and validation datasets must both be non-empty")

    train_sampler = (
        DistributedSampler(
            train_dataset,
            num_replicas=distributed["world_size"],
            rank=distributed["rank"],
            shuffle=True,
            seed=args.seed,
        )
        if distributed["enabled"]
        else None
    )
    val_sampler = (
        DistributedSampler(
            val_dataset,
            num_replicas=distributed["world_size"],
            rank=distributed["rank"],
            shuffle=False,
        )
        if distributed["enabled"]
        else None
    )
    loader_options = {
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "collate_fn": collate_ctc,
        "pin_memory": device.type == "cuda",
        "persistent_workers": args.num_workers > 0,
    }
    train_loader = DataLoader(
        train_dataset,
        shuffle=train_sampler is None,
        sampler=train_sampler,
        **loader_options,
    )
    val_loader = DataLoader(
        val_dataset,
        shuffle=False,
        sampler=val_sampler,
        **loader_options,
    )

    model = GlossCTCRecognizer(
        input_dim=args.input_dim,
        vocab_size=int(vocab["vocab_size_with_blank"]),
        model_dim=args.model_dim,
        conv_layers=args.conv_layers,
        conv_kernel=args.conv_kernel,
        lstm_hidden=args.lstm_hidden,
        lstm_layers=args.lstm_layers,
        dropout=args.dropout,
    ).to(device)
    if distributed["enabled"]:
        model = DistributedDataParallel(
            model,
            device_ids=[device.index] if device.type == "cuda" else None,
        )
    criterion = nn.CTCLoss(blank=int(vocab["blank_id"]), zero_infinity=False)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )

    run_config = serializable_run_config(
        args,
        vocab_path,
        train_dataset.summary(),
        val_dataset.summary(),
        distributed["world_size"],
    )
    run_config["model"] = unwrap_model(model).config()
    start_epoch = 0
    best_wer = float("inf")
    if args.resume is not None:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=True)
        unwrap_model(model).load_state_dict(checkpoint["model_state_dict"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_wer = float(checkpoint.get("best_wer", float("inf")))

    if distributed["is_main"]:
        write_json(output_dir / "run_config.json", run_config)
        print(
            json.dumps(
                {
                    "device": str(device),
                    "distributed": distributed,
                    "train": train_dataset.summary(),
                    "validation": val_dataset.summary(),
                    "vocab_size": vocab["vocab_size_with_blank"],
                },
                indent=2,
            ),
            flush=True,
        )

    try:
        for epoch in range(start_epoch, args.epochs):
            if train_sampler is not None:
                train_sampler.set_epoch(epoch)
            current_lr = learning_rate_for_epoch(
                args.lr, epoch, args.epochs, args.warmup_epochs
            )
            for group in optimizer.param_groups:
                group["lr"] = current_lr

            train_loss = train_epoch(
                model,
                train_loader,
                criterion,
                optimizer,
                device,
                args.precision,
                args.grad_clip,
            )
            validation = evaluate(
                model,
                val_loader,
                criterion,
                device,
                args.precision,
                int(vocab["blank_id"]),
            )
            epoch_metrics = {
                "epoch": epoch,
                "lr": current_lr,
                "train_loss": train_loss,
                "val_loss": validation["loss"],
                "val_wer": validation["wer"],
                "val_reference_tokens": validation["reference_tokens"],
            }
            improved = validation["wer"] < best_wer
            if improved:
                best_wer = validation["wer"]
            epoch_metrics["best_wer"] = best_wer

            if distributed["is_main"]:
                payload = checkpoint_payload(
                    model, optimizer, epoch, best_wer, run_config, epoch_metrics
                )
                atomic_torch_save(last_path, payload)
                if improved:
                    atomic_torch_save(checkpoint_dir / "best.pt", payload)
                append_metrics(output_dir / "metrics.jsonl", epoch_metrics)
                print(json.dumps(epoch_metrics), flush=True)
            if distributed["enabled"]:
                dist.barrier()
    finally:
        if distributed["enabled"] and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
