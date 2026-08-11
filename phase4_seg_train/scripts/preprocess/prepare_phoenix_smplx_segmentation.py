#!/usr/bin/env python3
"""Build Phase-4-compatible PHOENIX SMPL-X features and gloss annotations.

The source dataset is treated as read-only.  Each 133-D compact axis-angle
motion sequence is converted to the SOKE 256-D rot6d representation and
standardized with the train statistics shipped with the source dataset.
There is a one-to-one mapping between source motion frames and output frames.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List

import numpy as np
import torch


COMPACT_DIM = 133
ROT6D_DIM = 256
DEFAULT_POSTFIX = "_smplx_rot6d"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_number}: {exc}") from exc
            rows.append(row)
    return rows


def axis_angle_to_matrix(axis_angle: torch.Tensor) -> torch.Tensor:
    """Rodrigues conversion matching SOKE's SMPL-X feature implementation."""
    original_shape = axis_angle.shape
    if original_shape[-1] != 3:
        raise ValueError(f"Expected axis-angle [..., 3], got {tuple(original_shape)}")
    flat = axis_angle.reshape(-1, 3)
    angle = torch.linalg.norm(flat, dim=-1, keepdim=True)
    axis = flat / angle.clamp_min(1e-8)
    x, y, z = axis.unbind(-1)
    zeros = torch.zeros_like(x)
    skew = torch.stack(
        [zeros, -z, y, z, zeros, -x, -y, x, zeros], dim=-1
    ).reshape(-1, 3, 3)
    eye = torch.eye(3, dtype=flat.dtype, device=flat.device).expand(flat.shape[0], 3, 3)
    sin = torch.sin(angle).view(-1, 1, 1)
    cos = torch.cos(angle).view(-1, 1, 1)
    matrix = eye + sin * skew + (1.0 - cos) * torch.matmul(skew, skew)
    near_zero = (angle.view(-1) < 1e-8).view(-1, 1, 1)
    matrix = torch.where(near_zero, eye, matrix)
    return matrix.reshape(*original_shape[:-1], 3, 3)


def axis_group_to_rot6d(group: torch.Tensor, joint_count: int) -> torch.Tensor:
    group = group.reshape(group.shape[0], joint_count, 3)
    matrix = axis_angle_to_matrix(group)
    # SOKE stores the first two rotation-matrix columns, column-major.
    rot6d = torch.cat([matrix[..., :, 0], matrix[..., :, 1]], dim=-1)
    return rot6d.reshape(group.shape[0], joint_count * 6)


def compact_axis_angle_to_rot6d(compact: np.ndarray) -> np.ndarray:
    if compact.ndim != 2 or compact.shape[1] != COMPACT_DIM:
        raise ValueError(f"Expected motion [T, {COMPACT_DIM}], got {compact.shape}")
    value = torch.from_numpy(compact.astype(np.float32, copy=False))
    with torch.no_grad():
        output = torch.cat(
            [
                axis_group_to_rot6d(value[:, 0:30], 10),
                axis_group_to_rot6d(value[:, 30:75], 15),
                axis_group_to_rot6d(value[:, 75:120], 15),
                axis_group_to_rot6d(value[:, 120:123], 1),
                value[:, 123:133],
            ],
            dim=-1,
        )
    return output.numpy().astype(np.float32, copy=False)


def atomic_save_npy(path: Path, value: Any, *, allow_pickle: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("wb") as handle:
            np.save(handle, value, allow_pickle=allow_pickle)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def output_is_valid(path: Path, expected_frames: int) -> bool:
    if not path.is_file():
        return False
    try:
        value = np.load(path, mmap_mode="r", allow_pickle=False)
        return value.shape == (expected_frames, ROT6D_DIM) and value.dtype == np.float32
    except (OSError, ValueError):
        return False


def safe_source_path(data_root: Path, relative_path: str) -> Path:
    path = (data_root / relative_path).resolve()
    try:
        path.relative_to(data_root.resolve())
    except ValueError as exc:
        raise ValueError(f"Motion path escapes the source root: {relative_path}") from exc
    return path


def prepare_split(
    split: str,
    data_root: Path,
    feature_root: Path,
    annotation_root: Path,
    postfix: str,
    mean: np.ndarray,
    std: np.ndarray,
    overwrite: bool,
) -> Dict[str, Any]:
    manifest_path = data_root / "meta" / f"manifest_{split}.jsonl"
    rows = read_jsonl(manifest_path)
    annotations: Dict[Any, Any] = {"prefix": str(annotation_root)}
    output_dir = feature_root / split
    output_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    reused = 0
    total_frames = 0
    seen_names = set()

    for index, row in enumerate(rows):
        name = str(row["name"])
        if not name or Path(name).name != name:
            raise ValueError(f"Unsafe or empty sequence name: {name!r}")
        if name in seen_names:
            raise ValueError(f"Duplicate sequence name in {manifest_path}: {name}")
        seen_names.add(name)

        expected_frames = int(row["num_frames"])
        source_path = safe_source_path(data_root, str(row["motion_path"]))
        output_path = output_dir / f"{name}{postfix}.npy"
        if overwrite or not output_is_valid(output_path, expected_frames):
            with np.load(source_path, allow_pickle=False) as archive:
                if "motion" not in archive:
                    raise KeyError(f"Missing 'motion' in {source_path}")
                motion = np.asarray(archive["motion"], dtype=np.float32)
            if motion.shape != (expected_frames, COMPACT_DIM):
                raise ValueError(
                    f"Manifest/data mismatch for {name}: expected "
                    f"({expected_frames}, {COMPACT_DIM}), got {motion.shape}"
                )
            if not np.isfinite(motion).all():
                raise ValueError(f"Non-finite source motion in {source_path}")
            feature = compact_axis_angle_to_rot6d(motion)
            feature = ((feature - mean) / std).astype(np.float32, copy=False)
            if feature.shape != (expected_frames, ROT6D_DIM) or not np.isfinite(feature).all():
                raise ValueError(f"Invalid converted feature for {name}: {feature.shape}")
            atomic_save_npy(output_path, feature)
            written += 1
        else:
            reused += 1

        gloss = str(row["gloss"]).strip()
        if not gloss:
            raise ValueError(f"Empty gloss label for {name}")
        annotations[index] = {
            "fileid": name,
            "folder": name,
            "text": gloss,
            "gloss": gloss,
            "original_text": str(row.get("text", "")),
            "motion_path": str(row["motion_path"]),
            "fps": float(row.get("fps", 20.0)),
            "num_frames": expected_frames,
            "signer": row.get("signer"),
            "source_name": row.get("source_name"),
            "source_split": row.get("source_split", split),
            "source_fps": row.get("source_fps"),
            "source_num_frames": row.get("source_num_frames"),
            "source_pose_frames": row.get("source_pose_frames"),
        }
        total_frames += expected_frames

        if (index + 1) % 500 == 0 or index + 1 == len(rows):
            print(
                f"[{split}] {index + 1}/{len(rows)} sequences "
                f"(written={written}, reused={reused})",
                flush=True,
            )

    annotation_path = annotation_root / f"{split}_info_ml.npy"
    atomic_save_npy(annotation_path, annotations, allow_pickle=True)
    return {
        "split": split,
        "sequences": len(rows),
        "frames": total_frames,
        "written": written,
        "reused": reused,
        "manifest": str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "annotation": str(annotation_path),
    }


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("/media/cvpr/haomian/data/SOKE_FLOW/phoenix_upper_smplx"),
    )
    parser.add_argument(
        "--feature-root",
        type=Path,
        default=project_root / "assets" / "features" / "phoenix_smplx_rot6d",
    )
    parser.add_argument(
        "--annotation-root",
        type=Path,
        default=project_root / "assets" / "annotations" / "phoenix_smplx_gloss",
    )
    parser.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    parser.add_argument("--postfix", default=DEFAULT_POSTFIX)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_root = args.data_root.resolve()
    feature_root = args.feature_root.resolve()
    annotation_root = args.annotation_root.resolve()
    mean_path = data_root / "meta" / "mean_rot6d.npy"
    std_path = data_root / "meta" / "std_rot6d.npy"
    mean = np.asarray(np.load(mean_path, allow_pickle=False), dtype=np.float32)
    std = np.asarray(np.load(std_path, allow_pickle=False), dtype=np.float32)
    if mean.shape != (ROT6D_DIM,) or std.shape != (ROT6D_DIM,):
        raise ValueError(f"Expected 256-D rot6d stats, got mean={mean.shape}, std={std.shape}")
    if not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(std <= 0):
        raise ValueError("Normalization statistics must be finite and std must be positive")

    summaries = [
        prepare_split(
            split=split,
            data_root=data_root,
            feature_root=feature_root,
            annotation_root=annotation_root,
            postfix=args.postfix,
            mean=mean,
            std=std,
            overwrite=args.overwrite,
        )
        for split in args.splits
    ]
    summary = {
        "source_root": str(data_root),
        "source_is_read_only": True,
        "feature_root": str(feature_root),
        "annotation_root": str(annotation_root),
        "feature_representation": "compact_smplx_rot6d_standardized",
        "source_dimension": COMPACT_DIM,
        "feature_dimension": ROT6D_DIM,
        "frame_mapping": "one_to_one_with_source_motion",
        "label_field": "gloss",
        "postfix": args.postfix,
        "mean_path": str(mean_path),
        "mean_sha256": sha256_file(mean_path),
        "std_path": str(std_path),
        "std_sha256": sha256_file(std_path),
        "splits": summaries,
    }
    summary_path = annotation_root / "preprocessing_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = summary_path.with_name(f".{summary_path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        temporary.replace(summary_path)
    finally:
        temporary.unlink(missing_ok=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
