#!/usr/bin/env python3
"""Convert How2Sign annotations' `text` field to ASL gloss (phase1
combined_pipeline) so segment_alignment.py aligns frames against the
ASL-27K vocab gloss instead of the lowercase POS pseudo-gloss.

Reads the existing pseudo-gloss annotations
(`<src>/{split}_info_ml.npy`, each entry a dict with `original_text` =
raw English) and writes new annotations to `<out>/{split}_info_ml.npy`
where `text` = ASL gloss string (space-joined, multi-word signs joined
with '_', no punctuation). Every other field is preserved verbatim, so
fileid/start/end stay aligned with the CLIP features.

Env: run under `base` (has spaCy + en_core_web_sm). `spamo` lacks spaCy.

Usage:
  python convert_how2sign_aslgloss.py \
      --src-dir /home/nyuair/junyi/code/SpaMo_h2s/preprocess/how2sign \
      --out-dir /home/nyuair/junyi/code/SpaMo_h2s/preprocess/how2sign_aslgloss_full \
      --splits train val test
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

# phase1 combined_pipeline lives two levels up from phase5_segment/scripts/preprocess
PHASE1 = Path(__file__).resolve().parents[3] / "phase1_pseudo_gloss"
sys.path.insert(0, str(PHASE1))
sys.path.insert(0, str(PHASE1 / "asl_gloss_seprate"))

from combined_pipeline import combined_gloss_pipeline  # noqa: E402
from asl_gloss_extract import GlossVocab, _DEFAULT_GLOSS_CSV  # noqa: E402
import spacy  # noqa: E402


def load_entries(path: Path):
    raw = np.load(path, allow_pickle=True)
    if raw.shape == () and raw.dtype == object:
        raw = raw.item()
    if isinstance(raw, dict):
        keys = sorted(int(k) for k in raw.keys() if str(k) != "prefix")
        return [raw[k] for k in keys]
    return list(raw)


def save_entries(path: Path, entries):
    arr = np.empty(len(entries), dtype=object)
    for i, e in enumerate(entries):
        arr[i] = e
    np.save(path, arr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    ap.add_argument("--gloss-csv", default=str(_DEFAULT_GLOSS_CSV))
    ap.add_argument("--limit", type=int, default=0, help="0 = all (debug only)")
    args = ap.parse_args()

    src = Path(args.src_dir)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    print(f"[convert] loading vocab from {args.gloss_csv}", flush=True)
    vocab = GlossVocab(Path(args.gloss_csv))
    nlp = spacy.load("en_core_web_sm")

    grand_total = 0
    for split in args.splits:
        sp = src / f"{split}_info_ml.npy"
        if not sp.exists():
            print(f"[convert] WARN missing source {sp}, skip", flush=True)
            continue
        entries = load_entries(sp)
        if args.limit:
            entries = entries[: args.limit]
        n = len(entries)
        print(f"[convert] {split}: {n} entries", flush=True)
        t0 = time.time()
        empty = 0
        for i, e in enumerate(entries):
            src_text = (e.get("original_text") or e.get("text") or "").strip()
            if not src_text:
                e["text"] = ""
                empty += 1
                continue
            try:
                glosses = combined_gloss_pipeline(src_text, vocab, nlp)
            except Exception as exc:  # never abort the whole run on one sentence
                print(f"[convert] {split}[{i}] ERR {exc!r}; text=''", flush=True)
                glosses = []
            e["text"] = " ".join(glosses)
            if not e["text"]:
                empty += 1
            if (i + 1) % 500 == 0:
                rate = (i + 1) / max(time.time() - t0, 1e-6)
                eta = (n - i - 1) / max(rate, 1e-6)
                print(f"[convert] {split}: {i+1}/{n}  {rate:.1f}/s  ETA {eta/60:.1f}m",
                      flush=True)
        op = out / f"{split}_info_ml.npy"
        save_entries(op, entries)
        grand_total += n
        print(f"[convert] {split}: wrote {op}  ({n} entries, {empty} empty text, "
              f"{(time.time()-t0)/60:.1f}m)", flush=True)
        # show a few samples for eyeballing
        for e in entries[:3]:
            print(f"           e.g. {e.get('fileid')}: {e.get('text')[:70]!r}", flush=True)

    print(f"[convert] DONE total={grand_total}", flush=True)


if __name__ == "__main__":
    main()
