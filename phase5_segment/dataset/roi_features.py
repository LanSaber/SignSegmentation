"""Load frame-aligned feature sequences, including bbox ROI archives."""

from pathlib import Path
from typing import Tuple

import numpy as np


_FEATURE_FORMATS = {"npy", "roi_npz", "auto"}
_ROI_POOLING = {"mean", "score_weighted"}
_MISSING_POLICIES = {"nearest", "zero", "error"}


def feature_extensions(feature_format: str) -> Tuple[str, ...]:
    """Return candidate extensions in lookup order for a feature format."""
    if feature_format not in _FEATURE_FORMATS:
        raise ValueError(
            f"Unsupported feature_format={feature_format!r}; "
            f"expected one of {sorted(_FEATURE_FORMATS)}"
        )
    if feature_format == "npy":
        return (".npy",)
    if feature_format == "roi_npz":
        return (".npz",)
    return (".npy", ".npz")


def _fill_missing_frames(
    sequence: np.ndarray,
    valid: np.ndarray,
    policy: str,
    path: Path,
) -> np.ndarray:
    if policy not in _MISSING_POLICIES:
        raise ValueError(
            f"Unsupported roi_missing_frame_policy={policy!r}; "
            f"expected one of {sorted(_MISSING_POLICIES)}"
        )
    if valid.all() or policy == "zero":
        return sequence
    missing_count = int((~valid).sum())
    if policy == "error":
        raise ValueError(f"{path} has {missing_count} frames without ROI features")
    valid_indices = np.flatnonzero(valid)
    if valid_indices.size == 0:
        raise ValueError(f"{path} contains no usable ROI features")

    positions = np.arange(sequence.shape[0])
    right_pos = np.searchsorted(valid_indices, positions, side="left")
    right_pos = np.clip(right_pos, 0, valid_indices.size - 1)
    left_pos = np.clip(right_pos - 1, 0, valid_indices.size - 1)
    left = valid_indices[left_pos]
    right = valid_indices[right_pos]
    nearest = np.where(positions - left <= right - positions, left, right)
    sequence[~valid] = sequence[nearest[~valid]]
    return sequence


def load_roi_sequence(
    path: Path,
    pooling: str = "mean",
    missing_frame_policy: str = "nearest",
) -> np.ndarray:
    """Collapse variable face/hand ROI rows into one 2048-D vector per frame.

    The source archive stores one row per detected region and a one-based
    ``frame_index``. Pooling restores the original video timeline so the
    segmentation output remains expressed in video-frame coordinates.
    """
    if pooling not in _ROI_POOLING:
        raise ValueError(
            f"Unsupported roi_pooling={pooling!r}; "
            f"expected one of {sorted(_ROI_POOLING)}"
        )

    with np.load(path, allow_pickle=False) as archive:
        if "features" not in archive or "frame_index" not in archive:
            raise KeyError(f"{path} must contain 'features' and 'frame_index'")
        features = np.asarray(archive["features"], dtype=np.float32)
        frame_index = np.asarray(archive["frame_index"], dtype=np.int64)
        scores = (
            np.asarray(archive["score"], dtype=np.float32)
            if "score" in archive
            else np.ones(frame_index.shape, dtype=np.float32)
        )
        geometry_frames = (
            int(archive["box_geom"].shape[0]) if "box_geom" in archive else 0
        )

    if features.ndim != 2:
        raise ValueError(f"{path} features must have shape [N, D], got {features.shape}")
    if frame_index.ndim != 1 or frame_index.shape[0] != features.shape[0]:
        raise ValueError(
            f"{path} frame_index must have one entry per feature row; "
            f"got {frame_index.shape} for {features.shape}"
        )
    if features.shape[0] == 0:
        return np.zeros((geometry_frames, features.shape[1]), dtype=np.float32)
    if np.any(frame_index < 1):
        raise ValueError(f"{path} contains non-positive frame_index values")
    if not np.isfinite(features).all():
        raise ValueError(f"{path} contains non-finite feature values")

    frame_zero = frame_index - 1
    frame_count = max(geometry_frames, int(frame_index.max()))
    sequence = np.zeros((frame_count, features.shape[1]), dtype=np.float32)
    denominator = np.zeros(frame_count, dtype=np.float32)

    if pooling == "score_weighted":
        weights = np.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0)
        weights = np.clip(weights, 0.0, None)
        weights[weights == 0] = 1.0
    else:
        weights = np.ones(features.shape[0], dtype=np.float32)

    np.add.at(sequence, frame_zero, features * weights[:, None])
    np.add.at(denominator, frame_zero, weights)
    valid = denominator > 0
    sequence[valid] /= denominator[valid, None]
    return np.ascontiguousarray(
        _fill_missing_frames(sequence, valid, missing_frame_policy, path),
        dtype=np.float32,
    )


def load_feature_sequence(
    path: Path,
    feature_format: str = "auto",
    roi_pooling: str = "mean",
    roi_missing_frame_policy: str = "nearest",
) -> np.ndarray:
    """Load a conventional frame array or adapt an ROI archive."""
    if path.suffix == ".npz" or feature_format == "roi_npz":
        array = load_roi_sequence(
            path,
            pooling=roi_pooling,
            missing_frame_policy=roi_missing_frame_policy,
        )
    else:
        array = np.asarray(np.load(path, allow_pickle=False), dtype=np.float32)
    if array.ndim != 2:
        raise ValueError(f"{path} must resolve to [T, D], got {array.shape}")
    return np.ascontiguousarray(array, dtype=np.float32)
