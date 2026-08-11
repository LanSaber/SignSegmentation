"""Frame-level decoding helpers for temporal sign segmentation.

This module intentionally has no Torch/project imports so the decoding policy
can be tested independently from the multi-billion-parameter alignment model.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np


DecodedSegment = Dict[str, object]


def _validate_probability_inputs(
    frame_token_prob: np.ndarray, content_mask: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    probabilities = np.asarray(frame_token_prob, dtype=np.float64)
    mask = np.asarray(content_mask, dtype=bool)
    if probabilities.ndim != 2:
        raise ValueError(
            "frame_token_prob must have shape [num_frames, num_token_columns]"
        )
    if mask.ndim != 1 or mask.shape[0] != probabilities.shape[1]:
        raise ValueError(
            "content_mask must be one-dimensional and match the token columns"
        )
    if probabilities.shape[1] < 1:
        raise ValueError("frame_token_prob must contain the NULL column")
    if not np.isfinite(probabilities).all():
        raise ValueError("frame_token_prob contains NaN or infinite values")
    if (probabilities < 0).any():
        raise ValueError("frame_token_prob contains negative probabilities")
    return probabilities, mask


def _replace_short_word_runs_with_null(
    assignments: np.ndarray, min_word_segment_frames: int
) -> np.ndarray:
    """Replace non-NULL runs shorter than the requested duration with NULL."""
    if min_word_segment_frames <= 1 or assignments.size == 0:
        return assignments.copy()

    smoothed = assignments.copy()
    start = 0
    while start < assignments.size:
        token_col = int(assignments[start])
        end = start + 1
        while end < assignments.size and assignments[end] == token_col:
            end += 1
        if token_col != 0 and end - start < min_word_segment_frames:
            smoothed[start:end] = 0
        start = end
    return smoothed


def _assignments_to_segments(
    assignments: np.ndarray, probabilities: np.ndarray
) -> List[DecodedSegment]:
    segments: List[DecodedSegment] = []
    start = 0
    while start < assignments.size:
        token_col = int(assignments[start])
        end = start + 1
        while end < assignments.size and assignments[end] == token_col:
            end += 1
        score = float(probabilities[start:end, token_col].mean())
        segments.append(
            {
                "token_col": token_col,
                # preserve_null works directly at original-frame resolution;
                # there is no unique downsampled interval for a framewise run.
                "ds_start": -1,
                "ds_end": -1,
                "orig_start": int(start),
                "orig_end": int(end),
                "score": score,
                "is_null": token_col == 0,
            }
        )
        start = end
    return segments


def decode_preserve_null(
    frame_token_prob: np.ndarray,
    content_mask: np.ndarray,
    *,
    word_confidence_threshold: float = 0.0,
    word_null_margin: float = 0.0,
    min_word_segment_frames: int = 1,
) -> Tuple[List[DecodedSegment], float]:
    """Decode frame probabilities while retaining explicit NULL intervals.

    Column 0 is the model's NULL class. Other eligible columns are selected by
    ``content_mask``; punctuation/EOS columns remain excluded. A word wins a
    frame only when it reaches ``word_confidence_threshold`` and exceeds the
    NULL probability by more than ``word_null_margin``. Ties therefore resolve
    to NULL. Short word runs can optionally be converted back to NULL without
    ever expanding a word into neighboring frames.

    Returns:
        ``(segments, decoded_null_ratio)`` where segment ranges are zero-based
        half-open intervals at original-frame resolution.
    """
    probabilities, mask = _validate_probability_inputs(frame_token_prob, content_mask)
    if not 0.0 <= word_confidence_threshold <= 1.0:
        raise ValueError("word_confidence_threshold must be in [0, 1]")
    if word_null_margin < 0.0:
        raise ValueError("word_null_margin must be non-negative")
    if min_word_segment_frames < 1:
        raise ValueError("min_word_segment_frames must be at least 1")

    num_frames = probabilities.shape[0]
    if num_frames == 0:
        return [], 0.0

    content_columns = np.flatnonzero(mask)
    # build_content_mask deliberately excludes column 0. Enforce that
    # invariant here even if a custom caller accidentally includes it.
    content_columns = content_columns[content_columns != 0]
    assignments = np.zeros(num_frames, dtype=np.int64)

    if content_columns.size:
        word_probabilities = probabilities[:, content_columns]
        local_best = word_probabilities.argmax(axis=1)
        best_columns = content_columns[local_best]
        best_word_prob = word_probabilities[np.arange(num_frames), local_best]
        null_prob = probabilities[:, 0]
        word_wins = (best_word_prob >= word_confidence_threshold) & (
            best_word_prob > null_prob + word_null_margin
        )
        assignments[word_wins] = best_columns[word_wins]

    assignments = _replace_short_word_runs_with_null(
        assignments, min_word_segment_frames
    )
    segments = _assignments_to_segments(assignments, probabilities)
    decoded_null_ratio = float(np.mean(assignments == 0))
    return segments, decoded_null_ratio
