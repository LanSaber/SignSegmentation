#!/usr/bin/env python3
"""Build Phase-4 annotations from ``phase1_pseudo_gloss`` metadata labels.

The SOKE manifests are authoritative for the label, while the existing
How2Sign annotations remain authoritative for clip timing and video fields.
Inputs are read-only; output is written to a separate annotation directory.
Rows with an empty Phase-1 label are excluded because the alignment objective
requires at least one target word.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata-dir", type=Path, required=True)
    parser.add_argument("--source-annotations", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--feature-root", type=Path, required=True)
    parser.add_argument(
        "--feature-postfix",
        default="_s2wrapping_bbox_roi",
        help="Suffix between the metadata sample name and feature extension.",
    )
    parser.add_argument(
        "--feature-extension",
        default=".npz",
        help="Feature filename extension (default: .npz).",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "val", "test"],
    )
    return parser.parse_args()


def load_annotations(path: Path) -> list[dict[str, Any]]:
    raw = np.load(path, allow_pickle=True)
    if isinstance(raw, np.ndarray) and raw.shape == () and raw.dtype == object:
        raw = raw.item()
    if isinstance(raw, dict):
        keys = sorted(
            (key for key in raw if key != "prefix"),
            key=lambda key: int(key),
        )
        return [raw[key] for key in keys]
    if isinstance(raw, np.ndarray):
        return raw.tolist()
    raise ValueError(f"Unsupported annotation format: {path}")


def load_manifest(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                raise ValueError(f"{path}:{line_number}: empty line")
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number}: expected an object")
            rows.append(row)
    return rows


def md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_annotations(path: Path, rows: list[dict[str, Any]]) -> None:
    array = np.empty(len(rows), dtype=object)
    array[:] = rows
    np.save(path, array)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {
        "label_field": "phase1_pseudo_gloss",
        "metadata_dir": str(args.metadata_dir.resolve()),
        "source_annotations": str(args.source_annotations.resolve()),
        "feature_root": str(args.feature_root.resolve()),
        "empty_label_policy": "excluded",
        "splits": {},
    }

    for split in dict.fromkeys(args.splits):
        manifest_path = args.metadata_dir / f"manifest_{split}.jsonl"
        annotation_path = args.source_annotations / f"{split}_info_ml.npy"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Missing manifest: {manifest_path}")
        if not annotation_path.is_file():
            raise FileNotFoundError(f"Missing annotations: {annotation_path}")

        source_rows = load_annotations(annotation_path)
        source_by_name = {
            row.get("fileid") or row.get("id"): row for row in source_rows
        }
        if len(source_by_name) != len(source_rows):
            raise ValueError(f"{annotation_path}: duplicate or missing sample IDs")
        feature_dir = args.feature_root / split
        if not feature_dir.is_dir():
            raise FileNotFoundError(f"Missing feature directory: {feature_dir}")
        available_features = {path.name for path in feature_dir.iterdir()}

        output_rows = []
        seen = set()
        empty_names = []
        for line_number, metadata in enumerate(
            load_manifest(manifest_path), start=1
        ):
            name = metadata.get("name")
            if not isinstance(name, str) or not name:
                raise ValueError(
                    f"{manifest_path}:{line_number}: missing non-empty name"
                )
            if name in seen:
                raise ValueError(
                    f"{manifest_path}:{line_number}: duplicate name {name!r}"
                )
            seen.add(name)

            source = source_by_name.get(name)
            if source is None:
                raise ValueError(
                    f"{manifest_path}:{line_number}: no source annotation for {name}"
                )

            original_text = metadata.get("text")
            if not isinstance(original_text, str) or not original_text.strip():
                raise ValueError(
                    f"{manifest_path}:{line_number}: missing source text for {name}"
                )
            if source.get("original_text", "").strip() != original_text.strip():
                raise ValueError(
                    f"{manifest_path}:{line_number}: original-text mismatch for {name}"
                )

            label = metadata.get("phase1_pseudo_gloss")
            tokens = metadata.get("phase1_pseudo_gloss_tokens")
            if not isinstance(label, str) or not isinstance(tokens, list):
                raise ValueError(
                    f"{manifest_path}:{line_number}: missing Phase-1 fields for {name}"
                )
            if label != " ".join(tokens):
                raise ValueError(
                    f"{manifest_path}:{line_number}: label/token mismatch for {name}"
                )
            if not label.strip():
                empty_names.append(name)
                continue

            feature_path = (
                feature_dir
                / f"{name}{args.feature_postfix}{args.feature_extension}"
            )
            if feature_path.name not in available_features:
                raise FileNotFoundError(
                    f"Missing ROI feature for metadata row {name}: {feature_path}"
                )

            converted = dict(source)
            converted.update(
                {
                    "text": label,
                    "original_text": original_text,
                    "phase1_pseudo_gloss_tokens": tokens,
                    "phase1_pseudo_gloss_source": metadata.get(
                        "phase1_pseudo_gloss_source", ""
                    ),
                    "metadata_manifest": str(manifest_path.resolve()),
                }
            )
            output_rows.append(converted)

        output_path = args.output_dir / f"{split}_info_ml.npy"
        save_annotations(output_path, output_rows)
        summary["splits"][split] = {
            "manifest": str(manifest_path.resolve()),
            "manifest_md5": md5(manifest_path),
            "metadata_rows": len(seen),
            "written_rows": len(output_rows),
            "excluded_empty_labels": len(empty_names),
            "excluded_empty_label_names": empty_names,
            "output": str(output_path.resolve()),
        }
        print(
            f"[{split}] metadata={len(seen)} written={len(output_rows)} "
            f"excluded_empty={len(empty_names)} -> {output_path}",
            flush=True,
        )

    summary_path = args.output_dir / "conversion_summary.json"
    with summary_path.open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(f"[summary] {summary_path}", flush=True)


if __name__ == "__main__":
    main()
