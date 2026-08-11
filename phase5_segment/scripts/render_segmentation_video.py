#!/usr/bin/env python3
"""Render How2Sign videos with a frame-synchronised segmentation timeline.

The renderer consumes ``segmentation_log.json`` written by
``scripts/segment_alignment.py``.  It keeps every source video frame intact,
appends a panel below it, and draws:

* the currently active word,
* the complete word-segmentation timeline,
* a playhead locked to the decoded source-frame index, and
* frame/time progress.

Segment ranges are interpreted as zero-based half-open intervals
``[orig_start, orig_end)``.  Source audio is copied into the rendered video
when it exists.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import unicodedata
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:  # pragma: no cover - OpenCV/transliteration remains available
    Image = None
    ImageDraw = None
    ImageFont = None


FONT = cv2.FONT_HERSHEY_DUPLEX
LINE_TYPE = cv2.LINE_AA

UNICODE_FONT_CANDIDATES = (
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    Path("/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf"),
    Path("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"),
)
UNICODE_FONT_PATH = next(
    (path for path in UNICODE_FONT_CANDIDATES if path.is_file()), None
)
_UNICODE_FONT_CACHE: Dict[int, Any] = {}

# BGR colours selected for high contrast on the dark timeline panel.
PALETTE: Tuple[Tuple[int, int, int], ...] = (
    (72, 181, 255),
    (132, 220, 116),
    (244, 170, 83),
    (206, 131, 234),
    (91, 211, 214),
    (113, 126, 255),
    (223, 196, 96),
    (235, 129, 148),
    (155, 199, 93),
    (233, 151, 192),
    (116, 191, 238),
    (175, 150, 246),
)
NULL_COLOUR: Tuple[int, int, int] = (88, 91, 99)
UNINFERRED_COLOUR: Tuple[int, int, int] = (38, 40, 46)


@dataclass(frozen=True)
class VideoInfo:
    width: int
    height: int
    fps: float
    frame_count: int
    duration: float


@dataclass(frozen=True)
class RenderSegment:
    token: str
    start: int
    end: int
    score: float
    source_index: int
    lane: int
    colour: Tuple[int, int, int]
    is_null: bool


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return parsed


def _nonnegative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("expected a non-negative integer")
    return parsed


def _load_records(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    if isinstance(payload, list):
        records = payload
    elif isinstance(payload, dict):
        records = payload.get("results", payload.get("records"))
        if records is None:
            raise ValueError(
                f"{path} is an object but has neither a 'results' nor 'records' list"
            )
    else:
        raise ValueError(f"{path} must contain a JSON list or result object")

    if not isinstance(records, list):
        raise ValueError(f"{path} result container must be a list")
    return [record for record in records if isinstance(record, dict)]


def _parse_int_set(raw: Optional[str]) -> Optional[set[int]]:
    if raw is None:
        return None
    values = {int(value.strip()) for value in raw.split(",") if value.strip()}
    return values


def _select_records(
    records: Sequence[Dict[str, Any]],
    fileids: Sequence[str],
    indices: Optional[set[int]],
    limit: int,
) -> List[Dict[str, Any]]:
    requested_ids = set(fileids)
    selected = []
    for record in records:
        file_id = str(record.get("fileid") or record.get("id") or "")
        record_index = record.get("index")
        if requested_ids and file_id not in requested_ids:
            continue
        if indices is not None:
            try:
                if int(record_index) not in indices:
                    continue
            except (TypeError, ValueError):
                continue
        selected.append(record)
        if limit > 0 and len(selected) >= limit:
            break
    return selected


def _resolve_video(video_root: Path, split: str, file_id: str) -> Path:
    """Resolve both the local How2Sign layout and legacy flat layouts."""
    candidates = (
        video_root / split / "rgb_front" / "raw_videos" / f"{file_id}.mp4",
        video_root / split / "rgb_front" / f"{file_id}.mp4",
        video_root / split / f"{file_id}.mp4",
        video_root / f"{file_id}.mp4",
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"video not found for {file_id}; tried: "
        + ", ".join(str(candidate) for candidate in candidates)
    )


def _rate_to_float(raw: str) -> float:
    if not raw or raw == "0/0":
        return 0.0
    try:
        return float(Fraction(raw))
    except (ValueError, ZeroDivisionError):
        return 0.0


def _probe_video(video_path: Path, ffprobe_bin: str) -> VideoInfo:
    command = [
        ffprobe_bin,
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height,avg_frame_rate,r_frame_rate,nb_frames,duration",
        "-show_entries",
        "format=duration",
        "-of",
        "json",
        str(video_path),
    ]
    try:
        completed = subprocess.run(
            command,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        payload = json.loads(completed.stdout)
        stream = payload["streams"][0]
        width = int(stream["width"])
        height = int(stream["height"])
        fps = _rate_to_float(stream.get("avg_frame_rate", ""))
        if fps <= 0:
            fps = _rate_to_float(stream.get("r_frame_rate", ""))
        duration = float(
            stream.get("duration") or payload.get("format", {}).get("duration") or 0.0
        )
        raw_count = stream.get("nb_frames")
        frame_count = int(raw_count) if raw_count not in (None, "", "N/A") else 0
        if frame_count <= 0 and duration > 0 and fps > 0:
            frame_count = int(round(duration * fps))
        if width <= 0 or height <= 0 or fps <= 0 or frame_count <= 0:
            raise ValueError("ffprobe returned incomplete video metadata")
        if duration <= 0:
            duration = frame_count / fps
        return VideoInfo(width, height, fps, frame_count, duration)
    except (KeyError, IndexError, ValueError, subprocess.SubprocessError) as exc:
        # OpenCV metadata is an adequate fallback for unusual containers.
        capture = cv2.VideoCapture(str(video_path))
        try:
            if not capture.isOpened():
                raise RuntimeError(f"cannot open {video_path}") from exc
            width = int(round(capture.get(cv2.CAP_PROP_FRAME_WIDTH)))
            height = int(round(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
            fps = float(capture.get(cv2.CAP_PROP_FPS))
            frame_count = int(round(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
        finally:
            capture.release()
        if width <= 0 or height <= 0 or fps <= 0 or frame_count <= 0:
            raise RuntimeError(f"cannot determine metadata for {video_path}") from exc
        return VideoInfo(width, height, fps, frame_count, frame_count / fps)


def _prepare_segments(
    raw_segments: Iterable[Dict[str, Any]], frame_count: int
) -> Tuple[List[RenderSegment], List[str], int]:
    """Clip intervals for display and assign non-overlapping visual lanes."""
    aligned: List[Dict[str, Any]] = []
    unaligned: List[str] = []

    for source_index, raw in enumerate(raw_segments):
        if not isinstance(raw, dict):
            continue
        token = str(raw.get("token") or f"word_{source_index + 1}")
        try:
            start = int(raw.get("orig_start", -1))
            end = int(raw.get("orig_end", -1))
            score = float(raw.get("score", 0.0))
            token_col = int(raw.get("token_col", -1))
        except (TypeError, ValueError):
            unaligned.append(token)
            continue
        is_null = (
            bool(raw.get("is_null"))
            or token_col == 0
            or token.upper()
            in {
                "[NULL]",
                "NULL",
            }
        )

        if start < 0 or end <= start:
            unaligned.append(token)
            continue
        display_start = max(0, min(start, frame_count))
        display_end = max(0, min(end, frame_count))
        if display_end <= display_start:
            unaligned.append(token)
            continue
        aligned.append(
            {
                "token": token,
                "start": display_start,
                "end": display_end,
                "score": score,
                "source_index": source_index,
                "colour": (
                    NULL_COLOUR
                    if is_null
                    else PALETTE[max(0, token_col - 1) % len(PALETTE)]
                ),
                "is_null": is_null,
            }
        )

    # Intervals that overlap after attention-to-original-frame mapping are placed
    # on separate lanes so neither word is hidden.
    lane_ends: List[int] = []
    rendered: List[RenderSegment] = []
    for item in sorted(
        aligned, key=lambda value: (value["start"], value["end"], value["source_index"])
    ):
        lane = 0
        while lane < len(lane_ends) and item["start"] < lane_ends[lane]:
            lane += 1
        if lane == len(lane_ends):
            lane_ends.append(item["end"])
        else:
            lane_ends[lane] = item["end"]
        rendered.append(
            RenderSegment(
                token=item["token"],
                start=item["start"],
                end=item["end"],
                score=item["score"],
                source_index=item["source_index"],
                lane=lane,
                colour=item["colour"],
                is_null=item["is_null"],
            )
        )

    return rendered, unaligned, max(1, len(lane_ends))


def _needs_unicode_font(text: str) -> bool:
    return not text.isascii()


def _fallback_ascii(text: str) -> str:
    """Return a readable OpenCV fallback when no Unicode font is available."""
    german = str.maketrans(
        {
            "ä": "ae",
            "ö": "oe",
            "ü": "ue",
            "Ä": "Ae",
            "Ö": "Oe",
            "Ü": "Ue",
            "ß": "ss",
        }
    )
    normalised = unicodedata.normalize("NFKD", text.translate(german))
    return normalised.encode("ascii", errors="ignore").decode("ascii")


def _unicode_font(scale: float):
    if ImageFont is None or UNICODE_FONT_PATH is None:
        return None
    pixel_size = max(8, int(round(32.0 * scale)))
    font = _UNICODE_FONT_CACHE.get(pixel_size)
    if font is None:
        font = ImageFont.truetype(str(UNICODE_FONT_PATH), pixel_size)
        _UNICODE_FONT_CACHE[pixel_size] = font
    return font


def _text_size(text: str, scale: float, thickness: int = 1) -> Tuple[int, int]:
    text = str(text)
    if _needs_unicode_font(text):
        font = _unicode_font(scale)
        if font is not None:
            stroke_width = max(0, thickness - 1)
            left, top, right, bottom = font.getbbox(
                text, anchor="ls", stroke_width=stroke_width
            )
            return max(0, right - left), max(0, bottom - top)
        text = _fallback_ascii(text)
    (width, height), _ = cv2.getTextSize(text, FONT, scale, thickness)
    return width, height


def _put_text(
    image: np.ndarray,
    text: str,
    origin: Tuple[int, int],
    scale: float,
    colour: Tuple[int, int, int],
    thickness: int = 1,
) -> None:
    """Draw text with Pillow only when OpenCV cannot represent its Unicode."""
    text = str(text)
    if _needs_unicode_font(text):
        font = _unicode_font(scale)
        if font is not None and Image is not None and ImageDraw is not None:
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(rgb)
            draw = ImageDraw.Draw(pil_image)
            rgb_colour = tuple(reversed(colour))
            stroke_width = max(0, thickness - 1)
            draw.text(
                origin,
                text,
                font=font,
                fill=rgb_colour,
                anchor="ls",
                stroke_width=stroke_width,
                stroke_fill=rgb_colour,
            )
            image[:] = cv2.cvtColor(np.asarray(pil_image), cv2.COLOR_RGB2BGR)
            return
        text = _fallback_ascii(text)
    cv2.putText(image, text, origin, FONT, scale, colour, thickness, LINE_TYPE)


def _ellipsize(text: str, max_width: int, scale: float, thickness: int = 1) -> str:
    text = str(text)
    if _text_size(text, scale, thickness)[0] <= max_width:
        return text
    suffix = "..."
    if _text_size(suffix, scale, thickness)[0] > max_width:
        return ""
    low, high = 0, len(text)
    while low < high:
        mid = (low + high + 1) // 2
        candidate = text[:mid].rstrip() + suffix
        if _text_size(candidate, scale, thickness)[0] <= max_width:
            low = mid
        else:
            high = mid - 1
    return text[:low].rstrip() + suffix


def _foreground_for(colour: Tuple[int, int, int]) -> Tuple[int, int, int]:
    blue, green, red = colour
    luminance = 0.114 * blue + 0.587 * green + 0.299 * red
    return (20, 20, 20) if luminance >= 155 else (250, 250, 250)


def _draw_segment_label(
    image: np.ndarray,
    segment: RenderSegment,
    x0: int,
    x1: int,
    y0: int,
    y1: int,
) -> None:
    available_width = max(1, x1 - x0 - 6)
    token = str(segment.token)
    ordinal = "N" if segment.is_null else str(segment.source_index + 1)

    # Split compound glosses over two lines before shrinking the font.
    pieces = [piece for piece in token.replace(" ", "_").split("_") if piece]
    if len(pieces) >= 2 and y1 - y0 >= 34:
        split_at = max(1, math.ceil(len(pieces) / 2))
        lines = ("_".join(pieces[:split_at]), "_".join(pieces[split_at:]))
    else:
        lines = (token,)

    scale = 0.46
    while scale > 0.26 and any(
        _text_size(line, scale, 1)[0] > available_width for line in lines
    ):
        scale -= 0.03

    if any(_text_size(line, scale, 1)[0] > available_width for line in lines):
        lines = (ordinal,)
        scale = min(0.46, max(0.3, available_width / 22.0))

    colour = _foreground_for(segment.colour)
    line_heights = [_text_size(line, scale, 1)[1] for line in lines]
    gap = 3
    total_height = sum(line_heights) + gap * (len(lines) - 1)
    baseline_y = y0 + max(0, (y1 - y0 - total_height) // 2)
    for line, line_height in zip(lines, line_heights):
        width, _ = _text_size(line, scale, 1)
        x = x0 + max(2, (x1 - x0 - width) // 2)
        baseline_y += line_height
        _put_text(
            image,
            line,
            (x, baseline_y),
            scale,
            colour,
            1,
        )
        baseline_y += gap


def _panel_height(minimum: int, lane_count: int, has_unaligned: bool) -> int:
    required = 145 + lane_count * 46 + (26 if has_unaligned else 0)
    height = max(minimum, required)
    return height if height % 2 == 0 else height + 1


def _render_frame(
    source_frame: np.ndarray,
    frame_index: int,
    info: VideoInfo,
    record: Dict[str, Any],
    segments: Sequence[RenderSegment],
    unaligned: Sequence[str],
    lane_count: int,
    panel_height: int,
    output_width: int,
    sentence_label: str,
) -> np.ndarray:
    source_height, source_width = source_frame.shape[:2]
    output = np.full(
        (source_height + panel_height, output_width, 3),
        (24, 26, 30),
        dtype=np.uint8,
    )
    output[:source_height, :source_width] = source_frame
    if output_width > source_width:
        output[:source_height, source_width:] = (0, 0, 0)

    panel_top = source_height
    cv2.line(
        output,
        (0, panel_top),
        (output_width - 1, panel_top),
        (96, 101, 110),
        2,
        LINE_TYPE,
    )

    try:
        annotated_frames = int(
            record.get("num_inferred_frames")
            or record.get("num_orig_frames")
            or info.frame_count
        )
    except (TypeError, ValueError):
        annotated_frames = info.frame_count
    annotated_frames = max(0, min(annotated_frames, info.frame_count))

    active = [
        segment for segment in segments if segment.start <= frame_index < segment.end
    ]
    if frame_index >= annotated_frames and annotated_frames < info.frame_count:
        active_text = "UNINFERRED"
        active_colour = (83, 183, 255)
    elif active:
        active_text = " / ".join(segment.token for segment in active)
        active_colour = active[0].colour
    else:
        active_text = "UNASSIGNED"
        active_colour = (155, 158, 164)

    current_prefix = "Current word: "
    cv2.putText(
        output,
        current_prefix,
        (24, panel_top + 34),
        FONT,
        0.68,
        (205, 208, 214),
        1,
        LINE_TYPE,
    )
    prefix_width = _text_size(current_prefix, 0.68, 1)[0]
    current_label = _ellipsize(active_text, output_width - prefix_width - 240, 0.76, 2)
    _put_text(
        output,
        current_label,
        (24 + prefix_width, panel_top + 34),
        0.76,
        active_colour,
        2,
    )

    frame_text = f"Frame {frame_index + 1:,} / {info.frame_count:,}"
    frame_width = _text_size(frame_text, 0.52, 1)[0]
    cv2.putText(
        output,
        frame_text,
        (output_width - frame_width - 24, panel_top + 32),
        FONT,
        0.52,
        (205, 208, 214),
        1,
        LINE_TYPE,
    )

    sentence = str(record.get("text") or "")
    prefix = f"{sentence_label}: " if sentence_label else ""
    sentence_line = prefix + _ellipsize(
        sentence, output_width - _text_size(prefix, 0.44, 1)[0] - 48, 0.44, 1
    )
    _put_text(
        output,
        sentence_line,
        (24, panel_top + 66),
        0.44,
        (171, 176, 184),
        1,
    )

    timeline_left = 28
    timeline_right = output_width - 28
    timeline_width = max(1, timeline_right - timeline_left)
    timeline_top = panel_top + 86
    lane_height = 42

    for lane in range(lane_count):
        lane_y0 = timeline_top + lane * 46
        lane_y1 = lane_y0 + lane_height
        cv2.rectangle(
            output,
            (timeline_left, lane_y0),
            (timeline_right, lane_y1),
            (50, 53, 60),
            -1,
        )

    def frame_to_x(frame: float) -> int:
        ratio = max(0.0, min(1.0, frame / max(1, info.frame_count)))
        return timeline_left + int(round(ratio * timeline_width))

    for segment in segments:
        x0 = frame_to_x(segment.start)
        x1 = max(x0 + 1, frame_to_x(segment.end))
        y0 = timeline_top + segment.lane * 46
        y1 = y0 + lane_height
        is_active = segment in active
        colour = segment.colour
        if not is_active:
            colour = tuple(int(channel * 0.72) for channel in colour)
        cv2.rectangle(output, (x0, y0), (x1, y1), colour, -1)
        cv2.rectangle(
            output,
            (x0, y0),
            (x1, y1),
            (245, 245, 245) if is_active else (28, 30, 34),
            3 if is_active else 1,
        )
        _draw_segment_label(output, segment, x0, x1, y0, y1)

    if 0 < annotated_frames < info.frame_count:
        annotation_x = frame_to_x(annotated_frames)
        uninferred_bottom = timeline_top + lane_count * 46 - 4
        cv2.rectangle(
            output,
            (annotation_x, timeline_top),
            (timeline_right, uninferred_bottom),
            UNINFERRED_COLOUR,
            -1,
        )
        if timeline_right - annotation_x >= 110:
            label = "UNINFERRED"
            label_width = _text_size(label, 0.35, 1)[0]
            cv2.putText(
                output,
                label,
                (
                    annotation_x
                    + max(4, (timeline_right - annotation_x - label_width) // 2),
                    timeline_top + 25,
                ),
                FONT,
                0.35,
                (135, 179, 220),
                1,
                LINE_TYPE,
            )
        cv2.line(
            output,
            (annotation_x, timeline_top - 3),
            (annotation_x, uninferred_bottom),
            (83, 183, 255),
            2,
            LINE_TYPE,
        )

    playhead_x = frame_to_x(frame_index + 0.5)
    timeline_bottom = timeline_top + lane_count * 46 - 4
    cv2.line(
        output,
        (playhead_x, timeline_top - 8),
        (playhead_x, timeline_bottom + 5),
        (255, 255, 255),
        2,
        LINE_TYPE,
    )
    triangle = np.array(
        [
            [playhead_x - 6, timeline_top - 9],
            [playhead_x + 6, timeline_top - 9],
            [playhead_x, timeline_top - 2],
        ],
        dtype=np.int32,
    )
    cv2.fillConvexPoly(output, triangle, (255, 255, 255), LINE_TYPE)

    elapsed = frame_index / info.fps
    footer_y = timeline_bottom + 28
    footer = (
        f"{elapsed:0.2f}s / {info.duration:0.2f}s"
        f"   |   {100.0 * (frame_index + 1) / info.frame_count:0.1f}%"
    )
    try:
        decoded_null_ratio = float(record.get("decoded_null_ratio"))
    except (TypeError, ValueError):
        decoded_null_ratio = None
    if decoded_null_ratio is not None:
        footer += f"   |   decoded NULL {100.0 * decoded_null_ratio:0.1f}%"
    cv2.putText(
        output,
        footer,
        (24, footer_y),
        FONT,
        0.43,
        (171, 176, 184),
        1,
        LINE_TYPE,
    )

    if unaligned:
        missing = "Unaligned: " + ", ".join(unaligned)
        missing = _ellipsize(missing, output_width - 48, 0.4, 1)
        _put_text(
            output,
            missing,
            (24, footer_y + 24),
            0.4,
            (98, 190, 255),
            1,
        )

    return output


def _ffmpeg_command(
    ffmpeg_bin: str,
    source_video: Path,
    output_path: Path,
    width: int,
    height: int,
    fps: float,
    crf: int,
    preset: str,
    preserve_audio: bool,
) -> List[str]:
    command = [
        ffmpeg_bin,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-video_size",
        f"{width}x{height}",
        "-framerate",
        f"{fps:.12g}",
        "-i",
        "pipe:0",
    ]
    if preserve_audio:
        command.extend(["-i", str(source_video)])
    command.extend(["-map", "0:v:0"])
    if preserve_audio:
        command.extend(["-map", "1:a:0?"])
    command.extend(
        [
            "-c:v",
            "libx264",
            "-preset",
            preset,
            "-crf",
            str(crf),
            "-pix_fmt",
            "yuv420p",
        ]
    )
    if preserve_audio:
        command.extend(["-c:a", "aac", "-b:a", "128k"])
    command.extend(["-movflags", "+faststart", str(output_path)])
    return command


def _render_record(
    record: Dict[str, Any],
    source_video: Path,
    output_path: Path,
    ffmpeg_bin: str,
    ffprobe_bin: str,
    minimum_panel_height: int,
    crf: int,
    preset: str,
    preserve_audio: bool,
    strict_frame_count: bool,
    overwrite: bool,
    sentence_label: str,
) -> Tuple[str, List[str]]:
    if output_path.exists() and not overwrite:
        return "skipped", [f"output already exists: {output_path}"]

    info = _probe_video(source_video, ffprobe_bin)
    file_id = str(record.get("fileid") or record.get("id") or source_video.stem)
    warnings: List[str] = []
    try:
        logged_frames = int(record.get("num_orig_frames") or info.frame_count)
    except (TypeError, ValueError):
        logged_frames = info.frame_count
    if logged_frames != info.frame_count:
        message = (
            f"{file_id}: segmentation covers {logged_frames} frames but the video "
            f"contains {info.frame_count}; unmatched video frames remain gray"
        )
        if strict_frame_count:
            raise ValueError(message)
        warnings.append(message)

    raw_segments = record.get("segments") or []
    if not isinstance(raw_segments, list):
        raise ValueError(f"{file_id}: 'segments' must be a list")
    segments, unaligned, lane_count = _prepare_segments(raw_segments, info.frame_count)
    record_unaligned = record.get("unaligned_tokens") or []
    if isinstance(record_unaligned, list):
        for token in record_unaligned:
            token = str(token)
            if token and token not in unaligned:
                unaligned.append(token)
    panel_height = _panel_height(
        minimum_panel_height, lane_count, has_unaligned=bool(unaligned)
    )
    output_width = info.width if info.width % 2 == 0 else info.width + 1
    output_height = info.height + panel_height
    if output_height % 2:
        panel_height += 1
        output_height += 1

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(
        f".{output_path.stem}.partial-{os.getpid()}.mp4"
    )
    if temporary_path.exists():
        temporary_path.unlink()

    capture = cv2.VideoCapture(str(source_video))
    if not capture.isOpened():
        raise RuntimeError(f"cannot decode {source_video}")

    command = _ffmpeg_command(
        ffmpeg_bin=ffmpeg_bin,
        source_video=source_video,
        output_path=temporary_path,
        width=output_width,
        height=output_height,
        fps=info.fps,
        crf=crf,
        preset=preset,
        preserve_audio=preserve_audio,
    )
    process = subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    assert process.stdin is not None
    assert process.stderr is not None

    decoded_frames = 0
    failure: Optional[BaseException] = None
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            rendered = _render_frame(
                source_frame=frame,
                frame_index=decoded_frames,
                info=info,
                record=record,
                segments=segments,
                unaligned=unaligned,
                lane_count=lane_count,
                panel_height=panel_height,
                output_width=output_width,
                sentence_label=sentence_label,
            )
            process.stdin.write(rendered.tobytes())
            decoded_frames += 1
    except BaseException as exc:  # ensure encoder cleanup on broken pipes/interrupts
        failure = exc
    finally:
        capture.release()
        try:
            process.stdin.close()
        except BrokenPipeError as exc:
            failure = failure or exc

    stderr = process.stderr.read().decode("utf-8", errors="replace")
    return_code = process.wait()
    if failure is not None or return_code != 0:
        if temporary_path.exists():
            temporary_path.unlink()
        detail = stderr.strip() or str(failure) or f"ffmpeg exited {return_code}"
        raise RuntimeError(f"failed to render {file_id}: {detail}") from failure

    if decoded_frames != info.frame_count:
        message = (
            f"{file_id}: decoded {decoded_frames} frames although metadata reported "
            f"{info.frame_count}"
        )
        if strict_frame_count:
            if temporary_path.exists():
                temporary_path.unlink()
            raise ValueError(message)
        warnings.append(message)

    os.replace(temporary_path, output_path)
    return "rendered", warnings


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Append a frame-synchronised word-segmentation timeline to How2Sign MP4s"
        )
    )
    parser.add_argument(
        "--segmentation_json",
        type=Path,
        required=True,
        help="segmentation_log.json produced by segment_alignment.py",
    )
    parser.add_argument(
        "--video_root",
        type=Path,
        default=Path("/media/cvpr/haomian/data/how2sign/sentence_level"),
        help="How2Sign sentence_level root",
    )
    parser.add_argument(
        "--split",
        choices=("train", "val", "test"),
        required=True,
        help="Video split containing the file IDs in the segmentation log",
    )
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument(
        "--fileid",
        action="append",
        default=[],
        help="Render only this file ID; repeat to select more than one",
    )
    parser.add_argument(
        "--indices",
        type=str,
        default=None,
        help="Comma-separated annotation indices to render",
    )
    parser.add_argument(
        "--limit",
        type=_nonnegative_int,
        default=0,
        help="Maximum selected videos to render; 0 means all",
    )
    parser.add_argument(
        "--panel_height",
        type=_positive_int,
        default=220,
        help="Minimum appended panel height in pixels (default: 220)",
    )
    parser.add_argument("--crf", type=int, default=18, help="H.264 CRF (default: 18)")
    parser.add_argument(
        "--preset", type=str, default="medium", help="FFmpeg x264 preset"
    )
    parser.add_argument(
        "--no_audio",
        action="store_true",
        help="Do not preserve an audio stream from the source video",
    )
    parser.add_argument(
        "--strict_frame_count",
        action="store_true",
        help="Fail instead of warning when log and video frame counts differ",
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="Replace existing rendered videos"
    )
    parser.add_argument(
        "--sentence_label",
        type=str,
        default="Gloss",
        help="Caption before the full supervision sentence (default: Gloss)",
    )
    parser.add_argument(
        "--ffmpeg",
        type=str,
        default=None,
        help="FFmpeg executable (default: resolve from PATH)",
    )
    parser.add_argument(
        "--ffprobe",
        type=str,
        default=None,
        help="FFprobe executable (default: resolve from PATH)",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    ffmpeg_bin = args.ffmpeg or shutil.which("ffmpeg")
    ffprobe_bin = args.ffprobe or shutil.which("ffprobe")
    if not ffmpeg_bin:
        raise SystemExit("ffmpeg was not found; pass --ffmpeg explicitly")
    if not ffprobe_bin:
        raise SystemExit("ffprobe was not found; pass --ffprobe explicitly")
    if not 0 <= args.crf <= 51:
        raise SystemExit("--crf must be between 0 and 51")

    records = _load_records(args.segmentation_json)
    selected = _select_records(
        records=records,
        fileids=args.fileid,
        indices=_parse_int_set(args.indices),
        limit=args.limit,
    )
    if not selected:
        raise SystemExit("no segmentation records matched the selection")

    rendered_count = 0
    skipped_count = 0
    failed_count = 0
    for position, record in enumerate(selected, start=1):
        file_id = str(record.get("fileid") or record.get("id") or "")
        if not file_id:
            print(f"[{position}/{len(selected)}] ERROR: record has no fileid")
            failed_count += 1
            continue
        try:
            source_video = _resolve_video(args.video_root, args.split, file_id)
            output_path = args.output_dir / f"{Path(file_id).name}_segmentation.mp4"
            print(
                f"[{position}/{len(selected)}] {file_id} -> {output_path}",
                flush=True,
            )
            status, warnings = _render_record(
                record=record,
                source_video=source_video,
                output_path=output_path,
                ffmpeg_bin=ffmpeg_bin,
                ffprobe_bin=ffprobe_bin,
                minimum_panel_height=args.panel_height,
                crf=args.crf,
                preset=args.preset,
                preserve_audio=not args.no_audio,
                strict_frame_count=args.strict_frame_count,
                overwrite=args.overwrite,
                sentence_label=args.sentence_label,
            )
            for warning in warnings:
                print(f"  WARNING: {warning}")
            if status == "rendered":
                rendered_count += 1
            else:
                skipped_count += 1
        except Exception as exc:
            print(f"  ERROR: {exc}", file=sys.stderr)
            failed_count += 1

    print(
        f"Done: rendered={rendered_count}, skipped={skipped_count}, "
        f"failed={failed_count}"
    )
    return 1 if failed_count else 0


if __name__ == "__main__":
    raise SystemExit(main())
