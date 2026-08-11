"""CTC Viterbi forced alignment and robust midpoint boundary extraction."""

from __future__ import annotations

from typing import Any, Dict, List, Sequence

import numpy as np

from ctc_baseline.data import minimum_ctc_timesteps


NEGATIVE_INFINITY = -1.0e30


def even_segments(frame_count: int, token_count: int) -> List[List[int]]:
    if frame_count < 0 or token_count <= 0:
        raise ValueError(
            f"Expected frame_count >= 0 and token_count > 0, got {frame_count}, {token_count}"
        )
    base, remainder = divmod(frame_count, token_count)
    segments: List[List[int]] = []
    start = 0
    for index in range(token_count):
        length = base + int(index < remainder)
        end = start + length
        segments.append([start, end])
        start = end
    return segments


def ctc_viterbi_align(
    log_probabilities: np.ndarray,
    labels: Sequence[int],
    blank_id: int = 0,
) -> Dict[str, Any]:
    """Return the maximum-probability monotonic path through a CTC lattice."""
    log_probabilities = np.asarray(log_probabilities, dtype=np.float64)
    labels = [int(label) for label in labels]
    if log_probabilities.ndim != 2:
        raise ValueError(
            f"Expected log_probabilities [T,V], got {log_probabilities.shape}"
        )
    if not labels:
        raise ValueError("Cannot align an empty label sequence")
    frame_count, vocab_size = log_probabilities.shape
    required = minimum_ctc_timesteps(labels)
    if frame_count < required:
        raise ValueError(
            f"No valid CTC path: frames={frame_count}, required={required}"
        )
    if min(labels) < 0 or max([blank_id, *labels]) >= vocab_size:
        raise ValueError("A target label is outside the CTC vocabulary")

    extended = np.full(2 * len(labels) + 1, int(blank_id), dtype=np.int64)
    extended[1::2] = np.asarray(labels, dtype=np.int64)
    state_count = int(extended.shape[0])
    scores = np.full((frame_count, state_count), NEGATIVE_INFINITY, dtype=np.float64)
    backtrace = np.full((frame_count, state_count), -1, dtype=np.int32)
    scores[0, 0] = log_probabilities[0, blank_id]
    scores[0, 1] = log_probabilities[0, labels[0]]

    for frame in range(1, frame_count):
        for state in range(state_count):
            candidates = [(scores[frame - 1, state], state)]
            if state >= 1:
                candidates.append((scores[frame - 1, state - 1], state - 1))
            if (
                state >= 2
                and extended[state] != blank_id
                and extended[state] != extended[state - 2]
            ):
                candidates.append((scores[frame - 1, state - 2], state - 2))
            previous_score, previous_state = max(candidates, key=lambda item: item[0])
            if previous_score <= NEGATIVE_INFINITY / 2:
                continue
            scores[frame, state] = (
                previous_score + log_probabilities[frame, extended[state]]
            )
            backtrace[frame, state] = previous_state

    final_states = [state_count - 1, state_count - 2]
    final_state = max(final_states, key=lambda state: scores[-1, state])
    final_score = float(scores[-1, final_state])
    if final_score <= NEGATIVE_INFINITY / 2:
        raise ValueError("No valid final CTC state")

    state_path = np.empty(frame_count, dtype=np.int32)
    state = int(final_state)
    for frame in range(frame_count - 1, -1, -1):
        state_path[frame] = state
        if frame > 0:
            state = int(backtrace[frame, state])
            if state < 0:
                raise ValueError("Invalid CTC backtrace")
    return {
        "state_path": state_path,
        "extended_labels": extended,
        "score": final_score,
    }


def _midpoint(left_peak: int, right_peak: int) -> int:
    return int(np.floor((int(left_peak) + int(right_peak) + 1) / 2.0))


def _constrain_boundaries(
    boundaries: Sequence[int],
    frame_count: int,
    min_segment_frames: int,
) -> List[int]:
    result = [int(value) for value in boundaries]
    token_count = len(result) - 1
    minimum = max(1, int(min_segment_frames))
    if frame_count < token_count * minimum:
        raise ValueError(
            f"Cannot fit {token_count} segments of {minimum} frames into {frame_count}"
        )
    result[0] = 0
    result[-1] = frame_count
    for index in range(1, token_count):
        result[index] = max(result[index], result[index - 1] + minimum)
    for index in range(token_count - 1, 0, -1):
        result[index] = min(result[index], result[index + 1] - minimum)
    for index in range(1, token_count):
        result[index] = max(result[index], result[index - 1] + minimum)
    if any(
        right - left < minimum for left, right in zip(result, result[1:])
    ):
        raise ValueError("Failed to enforce minimum segment duration")
    return result


def extract_midpoint_segments(
    state_path: np.ndarray,
    labels: Sequence[int],
    log_probabilities: np.ndarray,
    min_segment_frames: int = 4,
) -> Dict[str, Any]:
    """Partition the timeline at midpoints between ordered CTC token peaks."""
    state_path = np.asarray(state_path, dtype=np.int32)
    log_probabilities = np.asarray(log_probabilities, dtype=np.float64)
    labels = [int(label) for label in labels]
    frame_count = int(state_path.shape[0])
    if log_probabilities.shape[0] != frame_count:
        raise ValueError("State path and log probabilities have different lengths")

    peak_frames: List[int] = []
    core_frames: List[int] = []
    confidence: List[float] = []
    for index, label in enumerate(labels):
        token_state = 2 * index + 1
        positions = np.flatnonzero(state_path == token_state)
        if positions.size == 0:
            raise ValueError(f"Token position {index} has no CTC core frames")
        posterior = np.exp(log_probabilities[positions, label])
        peak = int(positions[int(np.argmax(posterior))])
        peak_frames.append(peak)
        core_frames.append(int(positions.size))
        confidence.append(float(np.clip(np.mean(posterior), 0.0, 1.0)))

    boundaries = [0]
    boundaries.extend(
        _midpoint(left, right)
        for left, right in zip(peak_frames, peak_frames[1:])
    )
    boundaries.append(frame_count)
    boundaries = _constrain_boundaries(
        boundaries, frame_count, min_segment_frames
    )
    segments = [
        [int(start), int(end)] for start, end in zip(boundaries, boundaries[1:])
    ]
    return {
        "segments": segments,
        "confidence": confidence,
        "core_frames": core_frames,
        "peak_frames": peak_frames,
        "boundaries": boundaries,
    }


def forced_alignment_or_even_fallback(
    log_probabilities: np.ndarray,
    labels: Sequence[int],
    blank_id: int = 0,
    min_segment_frames: int = 4,
    fallback_reason: str = "",
) -> Dict[str, Any]:
    """Produce a complete, non-overlapping segmentation for one sentence."""
    frame_count = int(np.asarray(log_probabilities).shape[0])
    labels = [int(label) for label in labels]
    if fallback_reason:
        return {
            "segments": even_segments(frame_count, len(labels)),
            "confidence": [0.0] * len(labels),
            "core_frames": [0] * len(labels),
            "peak_frames": [None] * len(labels),
            "alignment_score": None,
            "fallback": True,
            "fallback_reason": fallback_reason,
        }
    try:
        alignment = ctc_viterbi_align(log_probabilities, labels, blank_id=blank_id)
        extracted = extract_midpoint_segments(
            alignment["state_path"],
            labels,
            log_probabilities,
            min_segment_frames=min_segment_frames,
        )
        return {
            **extracted,
            "alignment_score": float(alignment["score"]),
            "fallback": False,
            "fallback_reason": "",
        }
    except ValueError as exc:
        return {
            "segments": even_segments(frame_count, len(labels)),
            "confidence": [0.0] * len(labels),
            "core_frames": [0] * len(labels),
            "peak_frames": [None] * len(labels),
            "alignment_score": None,
            "fallback": True,
            "fallback_reason": str(exc),
        }
