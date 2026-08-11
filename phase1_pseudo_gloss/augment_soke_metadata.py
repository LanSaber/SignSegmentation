#!/usr/bin/env python3
"""Add Phase 1 pseudo-gloss labels to SOKE manifest JSONL files.

The existing ``pseudo_gloss*`` fields are frame-aligned SpaMo outputs and are
left untouched. This script adds three separate fields:

  - ``phase1_pseudo_gloss``
  - ``phase1_pseudo_gloss_tokens``
  - ``phase1_pseudo_gloss_source``

Every input is validated before generation starts. Writes use a temporary
file in the metadata directory followed by an atomic replacement, and
timestamped backups are created by default.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

import spacy

from asl_gloss_seprate.asl_gloss_extract import _DEFAULT_GLOSS_CSV, GlossVocab
from combined_pipeline import combined_gloss_pipeline


DEFAULT_META_DIR = Path(
    "/media/cvpr/haomian/data/SOKE_FLOW/how2sign_soke_upper_smplx/meta"
)
DEFAULT_SPLITS = ("train", "val", "test")
PHASE1_KEYS = {
    "phase1_pseudo_gloss",
    "phase1_pseudo_gloss_tokens",
    "phase1_pseudo_gloss_source",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Add Phase 1 pseudo-gloss labels to SOKE manifest metadata."
    )
    parser.add_argument("--meta-dir", type=Path, default=DEFAULT_META_DIR)
    parser.add_argument(
        "--splits",
        nargs="+",
        default=list(DEFAULT_SPLITS),
        help="Manifest splits to augment (default: train val test).",
    )
    parser.add_argument(
        "--gloss-csv",
        type=Path,
        default=_DEFAULT_GLOSS_CSV,
        help="ASL vocabulary CSV used by the combined pipeline.",
    )
    parser.add_argument(
        "--source",
        default=str(Path(__file__).resolve().parent / "combined_pipeline.py"),
        help="Provenance value stored in phase1_pseudo_gloss_source.",
    )
    parser.add_argument(
        "--summary-name",
        default="phase1_pseudo_gloss_augmentation_summary.json",
        help="Summary filename written under --meta-dir.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing phase1_pseudo_gloss* fields if present.",
    )
    parser.add_argument(
        "--no-backup",
        action="store_true",
        help="Do not create timestamped backups before replacing manifests.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and generate labels without writing manifests or backups.",
    )
    return parser.parse_args()


def manifest_path(meta_dir: Path, split: str) -> Path:
    return meta_dir / f"manifest_{split}.jsonl"


def iter_jsonl(path: Path) -> Iterable[tuple[int, dict[str, Any]]]:
    with path.open("r", encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, start=1):
            if not line.strip():
                raise ValueError(f"{path}:{line_no}: empty JSONL row")
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_no}: expected a JSON object")
            yield line_no, row


def collect_and_validate(
    meta_dir: Path,
    splits: list[str],
    overwrite: bool,
) -> tuple[dict[str, int], list[str]]:
    row_counts: dict[str, int] = {}
    unique_texts: dict[str, None] = {}

    for split in splits:
        path = manifest_path(meta_dir, split)
        if not path.is_file():
            raise FileNotFoundError(f"Missing manifest: {path}")

        names: set[str] = set()
        rows = 0
        for line_no, row in iter_jsonl(path):
            rows += 1
            name = row.get("name")
            if not isinstance(name, str) or not name:
                raise ValueError(f"{path}:{line_no}: missing non-empty 'name'")
            if name in names:
                raise ValueError(f"{path}:{line_no}: duplicate name {name!r}")
            names.add(name)

            text = row.get("text")
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"{path}:{line_no}: missing non-empty 'text'")
            unique_texts.setdefault(text, None)

            collisions = PHASE1_KEYS.intersection(row)
            if collisions and not overwrite:
                fields = ", ".join(sorted(collisions))
                raise ValueError(
                    f"{path}:{line_no}: Phase 1 fields already exist ({fields}); "
                    "use --overwrite to replace them"
                )

        row_counts[split] = rows
        print(
            f"[validate] {split}: {rows} rows, {len(names)} unique names",
            flush=True,
        )

    return row_counts, list(unique_texts)


def generate_labels(
    texts: list[str],
    gloss_csv: Path,
) -> dict[str, list[str]]:
    print("[generate] loading vocabulary and SpaCy model", flush=True)
    vocab = GlossVocab(gloss_csv)
    nlp = spacy.load("en_core_web_sm")

    labels: dict[str, list[str]] = {}
    total = len(texts)
    for index, text in enumerate(texts, start=1):
        labels[text] = combined_gloss_pipeline(text, vocab, nlp)
        if index % 500 == 0 or index == total:
            print(f"[generate] {index}/{total}", flush=True)
    return labels


def file_md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_manifest_atomic(
    path: Path,
    labels: dict[str, list[str]],
    source: str,
    timestamp: str,
) -> dict[str, int]:
    tmp_path = path.with_name(f".{path.name}.phase1_{timestamp}.tmp")
    rows = empty = tokens_total = 0

    try:
        with tmp_path.open("w", encoding="utf-8") as output:
            for _, row in iter_jsonl(path):
                tokens = labels[row["text"]]
                clean_row = {
                    key: value for key, value in row.items() if key not in PHASE1_KEYS
                }
                clean_row.update(
                    {
                        "phase1_pseudo_gloss": " ".join(tokens),
                        "phase1_pseudo_gloss_tokens": tokens,
                        "phase1_pseudo_gloss_source": source,
                    }
                )
                output.write(
                    json.dumps(
                        clean_row,
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
                )
                output.write("\n")
                rows += 1
                empty += int(not tokens)
                tokens_total += len(tokens)
        tmp_path.replace(path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise

    return {
        "rows": rows,
        "empty_phase1_pseudo_gloss": empty,
        "phase1_pseudo_gloss_tokens_total": tokens_total,
    }


def write_json_atomic(path: Path, value: dict[str, Any], timestamp: str) -> None:
    tmp_path = path.with_name(f".{path.name}.phase1_{timestamp}.tmp")
    try:
        with tmp_path.open("w", encoding="utf-8") as output:
            json.dump(value, output, ensure_ascii=False, indent=2)
            output.write("\n")
        tmp_path.replace(path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def validate_written_manifest(
    path: Path,
    expected_rows: int,
    source: str,
) -> None:
    rows = 0
    for line_no, row in iter_jsonl(path):
        rows += 1
        missing = PHASE1_KEYS.difference(row)
        if missing:
            fields = ", ".join(sorted(missing))
            raise RuntimeError(f"{path}:{line_no}: missing fields after write: {fields}")
        tokens = row["phase1_pseudo_gloss_tokens"]
        if not isinstance(tokens, list):
            raise RuntimeError(f"{path}:{line_no}: tokens field is not a list")
        if row["phase1_pseudo_gloss"] != " ".join(tokens):
            raise RuntimeError(f"{path}:{line_no}: string/token label mismatch")
        if row["phase1_pseudo_gloss_source"] != source:
            raise RuntimeError(f"{path}:{line_no}: source field mismatch")
    if rows != expected_rows:
        raise RuntimeError(f"{path}: expected {expected_rows} rows, found {rows}")


def main() -> None:
    args = parse_args()
    args.meta_dir = args.meta_dir.resolve()
    args.gloss_csv = args.gloss_csv.resolve()
    splits = list(dict.fromkeys(args.splits))

    if not args.meta_dir.is_dir():
        raise FileNotFoundError(f"Missing metadata directory: {args.meta_dir}")
    if not args.gloss_csv.is_file():
        raise FileNotFoundError(f"Missing ASL vocabulary: {args.gloss_csv}")
    if not splits:
        raise ValueError("At least one split is required")

    print(f"metadata: {args.meta_dir}", flush=True)
    print(f"vocabulary: {args.gloss_csv}", flush=True)
    print(f"splits: {', '.join(splits)}", flush=True)
    print(f"dry-run: {args.dry_run}", flush=True)

    row_counts, texts = collect_and_validate(
        args.meta_dir,
        splits,
        overwrite=args.overwrite,
    )
    print(f"[validate] {len(texts)} unique texts", flush=True)

    labels = generate_labels(texts, args.gloss_csv)
    timestamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    summary: dict[str, Any] = {
        "metadata_dir": str(args.meta_dir),
        "created_at": timestamp,
        "generator": args.source,
        "gloss_csv": str(args.gloss_csv),
        "gloss_csv_md5": file_md5(args.gloss_csv),
        "unique_texts": len(texts),
        "fields_added": sorted(PHASE1_KEYS),
        "existing_pseudo_gloss_fields_preserved": True,
        "dry_run": args.dry_run,
        "splits": {},
        "backups": {},
    }

    if args.dry_run:
        for split, count in row_counts.items():
            summary["splits"][split] = {"rows": count}
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    for split in splits:
        path = manifest_path(args.meta_dir, split)
        if not args.no_backup:
            backup = path.with_suffix(
                path.suffix + f".before_phase1_pseudo_gloss_{timestamp}.bak"
            )
            shutil.copyfile(path, backup)
            summary["backups"][split] = str(backup)
            print(f"[backup] {split}: {backup}", flush=True)

        stats = write_manifest_atomic(path, labels, args.source, timestamp)
        if stats["rows"] != row_counts[split]:
            raise RuntimeError(
                f"{split}: wrote {stats['rows']} rows, expected {row_counts[split]}"
            )
        validate_written_manifest(path, row_counts[split], args.source)
        summary["splits"][split] = stats
        print(
            f"[write] {split}: {stats['rows']} rows, "
            f"{stats['empty_phase1_pseudo_gloss']} empty labels",
            flush=True,
        )

    summary_path = args.meta_dir / args.summary_name
    write_json_atomic(summary_path, summary, timestamp)
    print(f"[summary] {summary_path}", flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
