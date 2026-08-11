#!/usr/bin/env python3
"""Import ASL dictionary videos into data_raw/word_lib/<WORD>/.

Pulls ASL videos (one mp4 per signing of a gloss) from a Uni-Sign / SLRT
ASL pool and drops them into the word_lib layout used by Phase 6 concat
augmentation:

    data_raw/word_lib/<WORD>/
      org_clip_001.mp4              # the originally-shot word video (already there)
      asl_<utterance_id>.mp4        # newly imported from the ASL pool
      asl_<utterance_id>.mp4
      ...

These ASL clips become the C-category source for
preprocess/06b_build_concat_aug.py — concatenated in token order to
synthesize new training sentences.

Sources (defaults match nyuair@10.224.36.127):
  --vocab-jsonl  ~/junyi/unisign/Uni-Sign/data/ASL/train.jsonl
  --video-pool   ~/junyi/SLRT/data/aslData/videos/

Each line of train.jsonl has the schema
  {"utterance_id": "...", "video_path": "dataset/asl/videos/<uid>.mp4",
   "tokens": ["above"]}
The video filename (basename of video_path) must exist in --video-pool.

Lookup:
  1. Build a phrase → [utterance_ids] index from --vocab-jsonl. Phrase is
     `" ".join(record["tokens"]).lower()`.
  2. For each WORD in --needed-glosses (file with one UPPER-WITH-DASHES
     gloss per line) or each subdir of --word-lib (if --needed-glosses
     omitted), normalize <WORD> → "lower with spaces" and look up.
  3. Per match, copy (or symlink with --link) the mp4 from the pool into
     word_lib/<WORD>/asl_<uid>.mp4, capping at --max-per-gloss.

Usage:
  # default paths, populate data_raw/word_lib/ for already-existing dirs
  python phase1_pseudo_gloss/asl_gloss_seprate/import_asl_videos.py \\
      --word-lib data_raw/word_lib

  # explicit gloss list, custom pool
  python phase1_pseudo_gloss/asl_gloss_seprate/import_asl_videos.py \\
      --word-lib data_raw/word_lib \\
      --needed-glosses /tmp/glosses.txt \\
      --vocab-jsonl /path/to/train.jsonl \\
      --video-pool /path/to/aslData/videos \\
      --max-per-gloss 5 \\
      --link
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path

DEFAULT_VOCAB_JSONL = Path.home() / "junyi/unisign/Uni-Sign/data/ASL/train.jsonl"
DEFAULT_VIDEO_POOL  = Path.home() / "junyi/SLRT/data/aslData/videos"


def gloss_to_dir(gloss: str) -> str:
    """Canonical word_lib directory name (matches test_real/build_data_raw.py).

    Upper-cased, non-alphanumeric → '-', dashes collapsed.
    The chatsign canonical convention is UPPER-WITH-DASHES (e.g. ABU-DHABI),
    NOT UPPER_WITH_UNDERSCORES — even though phase 1 emits glosses with
    underscores. 06b_build_concat_aug.py and this importer both expect the
    dash form; using underscores would silently break C-category lookups."""
    g = gloss.strip().upper()
    g = re.sub(r"[^\w\s-]", "", g)
    g = re.sub(r"[\s_]+", "-", g)
    g = re.sub(r"-+", "-", g).strip("-")
    return g


def dir_to_phrase(dir_name: str) -> str:
    """Reverse of gloss_to_dir at the lookup boundary: 'ABU-DHABI' → 'abu dhabi'."""
    return dir_name.replace("-", " ").lower()


def assert_word_lib_naming(word_lib: Path) -> None:
    """Hard-fail if any subdir uses UPPER_UNDERSCORE form. The chatsign flow
    requires UPPER-WITH-DASHES so 06b_build_concat_aug.py / tok_to_word can
    look up `<WORD>` directly. A mixed tree silently breaks concat-aug C
    category."""
    bad: list[str] = []
    for d in word_lib.iterdir():
        if not d.is_dir():
            continue
        # underscore form when it would be different from dash form
        # (e.g. 'ABU_DHABI' is bad; 'ACHIEVE' is fine — no separator)
        if "_" in d.name and "-" not in d.name:
            bad.append(d.name)
    if bad:
        sample = ", ".join(bad[:5])
        more = f" (+{len(bad)-5} more)" if len(bad) > 5 else ""
        raise RuntimeError(
            f"REFUSING TO RUN: {len(bad)} word_lib dir(s) use UPPER_UNDERSCORE "
            f"form, but the chatsign canonical convention is UPPER-WITH-DASHES "
            f"(e.g. ABU-DHABI, not ABU_DHABI). Mixing the two breaks "
            f"06b_build_concat_aug.py lookups silently.\n\n"
            f"  Offenders: {sample}{more}\n\n"
            f"Rename them, e.g.:\n"
            f"  for d in {word_lib}/*; do mv \"$d\" \"$(echo $d | tr '_' '-')\"; done"
        )


def build_phrase_index(vocab_jsonl: Path) -> dict[str, list[str]]:
    """phrase → list of utterance_ids that signed it."""
    idx: dict[str, list[str]] = defaultdict(list)
    n = 0
    with open(vocab_jsonl) as f:
        for line in f:
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            tokens = rec.get("tokens") or []
            uid = rec.get("utterance_id")
            if not uid or not tokens:
                continue
            phrase = " ".join(t.strip() for t in tokens).lower()
            idx[phrase].append(uid)
            n += 1
    print(f"  indexed {n} utterances → {len(idx)} unique phrases", flush=True)
    return idx


def load_needed_glosses(arg_path: Path | None, word_lib: Path) -> list[str]:
    if arg_path:
        glosses = [g.strip() for g in arg_path.read_text().splitlines() if g.strip()]
        print(f"  --needed-glosses: {len(glosses)} from {arg_path}")
    else:
        glosses = [d.name for d in sorted(word_lib.iterdir()) if d.is_dir()]
        print(f"  scanning existing word_lib dirs: {len(glosses)}")
    return glosses


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--word-lib", type=Path, required=True,
                    help="data_raw/word_lib root; will create <WORD>/ dirs as needed")
    ap.add_argument("--needed-glosses", type=Path, default=None,
                    help="Optional file with one gloss per line (e.g. UPPER-WITH-DASHES). "
                         "If omitted, scan existing subdirs of --word-lib.")
    ap.add_argument("--vocab-jsonl", type=Path, default=DEFAULT_VOCAB_JSONL,
                    help=f"Uni-Sign ASL train.jsonl (default {DEFAULT_VOCAB_JSONL})")
    ap.add_argument("--video-pool", type=Path, default=DEFAULT_VIDEO_POOL,
                    help=f"Directory containing the actual mp4 files "
                         f"(default {DEFAULT_VIDEO_POOL})")
    ap.add_argument("--max-per-gloss", type=int, default=10,
                    help="Cap on asl_*.mp4 copied per gloss (default 10)")
    ap.add_argument("--link", action="store_true",
                    help="Symlink instead of copy (saves disk; breaks if pool moves)")
    ap.add_argument("--manifest-out", type=Path, default=None,
                    help="Manifest JSON path (default: <word-lib>/../word_lib_asl_manifest.json)")
    ap.add_argument("--dry-run", action="store_true",
                    help="Plan only, do not write")
    args = ap.parse_args()

    if not args.vocab_jsonl.exists():
        print(f"REFUSING: --vocab-jsonl {args.vocab_jsonl} not found", file=sys.stderr)
        sys.exit(2)
    if not args.video_pool.exists():
        print(f"REFUSING: --video-pool {args.video_pool} not found", file=sys.stderr)
        sys.exit(2)

    args.word_lib.mkdir(parents=True, exist_ok=True)
    assert_word_lib_naming(args.word_lib)
    manifest_path = args.manifest_out or (args.word_lib.parent / "word_lib_asl_manifest.json")

    print(f"vocab-jsonl: {args.vocab_jsonl}")
    print(f"video-pool:  {args.video_pool}")
    print(f"word-lib:    {args.word_lib}")
    print(f"max/gloss:   {args.max_per_gloss}    link: {args.link}    dry-run: {args.dry_run}")
    print()

    print(f"[1/3] indexing utterances …", flush=True)
    phrase_idx = build_phrase_index(args.vocab_jsonl)

    print(f"[2/3] resolving needed glosses …", flush=True)
    glosses = load_needed_glosses(args.needed_glosses, args.word_lib)

    pool_files = {p.name for p in args.video_pool.glob("*.mp4")}
    print(f"  --video-pool has {len(pool_files)} mp4s")

    manifest: dict[str, dict] = {}
    n_copied = 0
    n_missing_phrase = 0
    n_missing_pool = 0
    t0 = time.time()

    print(f"[3/3] importing videos …", flush=True)
    for i, dir_name in enumerate(glosses, 1):
        canonical = gloss_to_dir(dir_name)
        phrase = dir_to_phrase(canonical)
        word_dir = args.word_lib / canonical
        if not args.dry_run:
            word_dir.mkdir(parents=True, exist_ok=True)

        uids = phrase_idx.get(phrase, [])
        if not uids:
            manifest[canonical] = {"word_lib_dir": canonical, "phrase": phrase,
                                   "mp4s": [], "count": 0, "note": "no_phrase_match"}
            n_missing_phrase += 1
            continue

        chosen: list[dict] = []
        for uid in uids[: args.max_per_gloss]:
            mp4_name = f"{uid}.mp4"
            if mp4_name not in pool_files:
                chosen.append({"uid": uid, "status": "missing_in_pool", "tier": "tier1_exact"})
                n_missing_pool += 1
                continue
            src = args.video_pool / mp4_name
            dst = word_dir / f"asl_{uid}.mp4"
            if dst.exists() or dst.is_symlink():
                chosen.append({"uid": uid, "status": "already_present", "tier": "tier1_exact"})
                continue
            if not args.dry_run:
                if args.link:
                    dst.symlink_to(src.resolve())
                else:
                    shutil.copy2(src, dst)
            chosen.append({"uid": uid, "status": "linked" if args.link else "copied",
                           "tier": "tier1_exact"})
            n_copied += 1

        manifest[canonical] = {
            "word_lib_dir": canonical,
            "phrase": phrase,
            "mp4s": chosen,
            "count": sum(1 for c in chosen if c["status"] in ("copied", "linked", "already_present")),
        }

        if i % 50 == 0 or i == len(glosses):
            elapsed = time.time() - t0
            rate = i / elapsed if elapsed > 0 else 0
            print(f"  [{i:5d}/{len(glosses)}]  copied={n_copied}  "
                  f"no_phrase={n_missing_phrase}  pool_miss={n_missing_pool}  "
                  f"{elapsed:5.0f}s elapsed  {rate:5.1f}/s", flush=True)

    if not args.dry_run:
        manifest_path.write_text(json.dumps(manifest, indent=2))
        print(f"\nmanifest written: {manifest_path}")

    print()
    print("=== Summary ===")
    print(f"  glosses processed:   {len(glosses)}")
    print(f"  with phrase match:   {len(glosses) - n_missing_phrase}")
    print(f"  no phrase match:     {n_missing_phrase}")
    print(f"  files copied/linked: {n_copied}")
    print(f"  pool-miss (uid in train.jsonl but mp4 absent): {n_missing_pool}")


if __name__ == "__main__":
    main()
