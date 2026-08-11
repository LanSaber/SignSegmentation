#!/usr/bin/env python3
"""Run the CTC trainer and forward rank-zero epoch metrics to Weights & Biases."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional


METRIC_KEYS = {
    "epoch",
    "lr",
    "train_loss",
    "val_loss",
    "val_wer",
    "val_reference_tokens",
    "best_wer",
}


def parse_args() -> tuple[argparse.Namespace, List[str]]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wandb-project", required=True)
    parser.add_argument("--wandb-run-name", required=True)
    parser.add_argument("--wandb-id", default=None)
    parser.add_argument("--wandb-dir", type=Path, required=True)
    parser.add_argument("--wandb-resume", choices=["allow", "must", "never"], default="allow")
    args, trainer_args = parser.parse_known_args()
    if trainer_args and trainer_args[0] == "--":
        trainer_args = trainer_args[1:]
    if not trainer_args:
        parser.error("CTC trainer arguments must follow '--'")
    return args, trainer_args


def slurm_rank() -> int:
    return int(os.environ.get("RANK", os.environ.get("SLURM_PROCID", "0")))


def metric_payload(line: str) -> Optional[Dict[str, Any]]:
    try:
        value = json.loads(line)
    except json.JSONDecodeError:
        return None
    if not isinstance(value, dict) or "epoch" not in value:
        return None
    payload = {key: value[key] for key in METRIC_KEYS if key in value}
    return payload if "epoch" in payload else None


def wandb_config(trainer_args: List[str]) -> Dict[str, Any]:
    return {
        "trainer_module": "ctc_baseline.train",
        "trainer_args": trainer_args,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_nodes": os.environ.get("SLURM_JOB_NUM_NODES"),
        "world_size": os.environ.get("WORLD_SIZE", os.environ.get("SLURM_NTASKS", "1")),
    }


def main() -> int:
    args, trainer_args = parse_args()
    rank = slurm_rank()
    is_main = rank == 0
    args.wandb_dir.mkdir(parents=True, exist_ok=True)

    command = [sys.executable, "-m", "ctc_baseline.train", *trainer_args]
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    run = None
    if is_main:
        import wandb

        resume = None if args.wandb_resume == "never" else args.wandb_resume
        run = wandb.init(
            project=args.wandb_project,
            name=args.wandb_run_name,
            id=args.wandb_id,
            resume=resume,
            dir=str(args.wandb_dir),
            config=wandb_config(trainer_args),
            job_type="ctc_gloss_training",
        )
        print(f"W&B run: {run.url}", flush=True)

    assert process.stdout is not None
    for line in process.stdout:
        print(line, end="", flush=True)
        if run is not None:
            payload = metric_payload(line)
            if payload is not None:
                run.log(payload, step=int(payload["epoch"]))

    return_code = process.wait()
    if run is not None:
        run.finish(exit_code=return_code)
    return return_code


if __name__ == "__main__":
    raise SystemExit(main())
