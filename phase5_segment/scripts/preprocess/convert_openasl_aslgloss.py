#!/usr/bin/env python3
"""Build OpenASL ASL-gloss split TSVs for segment_alignment.py.

Mirrors convert_how2sign_aslgloss.py but for OpenASL:

  1. read the master ``openasl-v1.0.tsv``;
  2. keep only rows whose ``vid`` has an extracted CLIP feature
     (``{vid}_s2wrapping.npy``) in ``--feature-dir``;
  3. keep the OFFICIAL split column (``valid`` -> ``val``) — no re-split;
  4. convert each row's ``raw-text`` (English) to ASL gloss via phase1
     ``combined_gloss_pipeline`` and write it into the ``tokenized-text``
     column (this is the column segment_alignment.py's load_annotations
     reads as ``text`` for OpenASL). ``raw-text`` is kept verbatim;
  5. emit ``<out>/openasl-v1.0-{train,val,test}.tsv``.

Env: run under ``base`` (has spaCy + en_core_web_sm). ``spamo`` lacks spaCy.

Usage:
  python convert_openasl_aslgloss.py \
      --master-tsv  /home/.../OpenASL/data/openasl-v1.0.tsv \
      --feature-dir /home/.../phase5_segment/data/openasl_feat_merged \
      --out-dir     /home/.../phase5_segment/data/openasl_aslgloss
"""
import argparse
import os
import sys
import time
from pathlib import Path

import pandas as pd

# phase1 combined_pipeline lives two levels up from phase5_segment/scripts/preprocess
PHASE1 = Path(__file__).resolve().parents[3] / "phase1_pseudo_gloss"
sys.path.insert(0, str(PHASE1))
sys.path.insert(0, str(PHASE1 / "asl_gloss_seprate"))

from combined_pipeline import combined_gloss_pipeline  # noqa: E402
from asl_gloss_extract import GlossVocab, _DEFAULT_GLOSS_CSV  # noqa: E402
import spacy  # noqa: E402

# official OpenASL split label -> our mode name
SPLIT_MAP = {"train": "train", "valid": "val", "val": "val", "test": "test"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--master-tsv", required=True)
    ap.add_argument("--feature-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--gloss-csv", default=str(_DEFAULT_GLOSS_CSV))
    ap.add_argument("--limit", type=int, default=0, help="0 = all (debug only)")
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # --- feature vid set ---
    feat_dir = args.feature_dir
    feat_vids = {
        f[: -len("_s2wrapping.npy")]
        for f in os.listdir(feat_dir)
        if f.endswith("_s2wrapping.npy")
    }
    print(f"[convert] {len(feat_vids)} feature vids in {feat_dir}", flush=True)

    # --- master TSV, filter to vids with features ---
    df = pd.read_csv(args.master_tsv, sep="\t", low_memory=False)
    print(f"[convert] master rows: {len(df)}", flush=True)
    df = df[df["vid"].isin(feat_vids)].copy()
    print(f"[convert] rows with features: {len(df)}", flush=True)
    df["mode"] = df["split"].map(SPLIT_MAP)
    unknown = df["mode"].isna().sum()
    if unknown:
        print(f"[convert] WARN {unknown} rows with unknown split, dropped", flush=True)
        df = df[df["mode"].notna()].copy()

    print(f"[convert] loading vocab from {args.gloss_csv}", flush=True)
    vocab = GlossVocab(Path(args.gloss_csv))
    nlp = spacy.load("en_core_web_sm")

    # --- convert raw-text -> ASL gloss into tokenized-text ---
    raw_texts = df["raw-text"].fillna("").astype(str).str.strip().tolist()
    n = len(raw_texts)
    if args.limit:
        raw_texts = raw_texts[: args.limit]
        df = df.iloc[: args.limit].copy()
        n = len(raw_texts)
    gloss_col = []
    empty = 0
    t0 = time.time()
    for i, src_text in enumerate(raw_texts):
        if not src_text:
            gloss_col.append("")
            empty += 1
        else:
            try:
                glosses = combined_gloss_pipeline(src_text, vocab, nlp)
            except Exception as exc:  # never abort the whole run on one sentence
                print(f"[convert] row[{i}] ERR {exc!r}; gloss=''", flush=True)
                glosses = []
            g = " ".join(glosses)
            gloss_col.append(g)
            if not g:
                empty += 1
        if (i + 1) % 500 == 0:
            rate = (i + 1) / max(time.time() - t0, 1e-6)
            eta = (n - i - 1) / max(rate, 1e-6)
            print(f"[convert] {i+1}/{n}  {rate:.1f}/s  ETA {eta/60:.1f}m", flush=True)
    df["tokenized-text"] = gloss_col
    print(f"[convert] gloss done ({n} rows, {empty} empty, "
          f"{(time.time()-t0)/60:.1f}m)", flush=True)

    # --- write per-split TSVs ---
    for mode in ["train", "val", "test"]:
        sub = df[df["mode"] == mode].drop(columns=["mode"])
        op = out / f"openasl-v1.0-{mode}.tsv"
        sub.to_csv(op, sep="\t", index=False)
        print(f"[convert] {mode}: wrote {op}  ({len(sub)} rows)", flush=True)
        for _, r in sub.head(3).iterrows():
            print(f"           e.g. {r['vid']}: {str(r['tokenized-text'])[:70]!r}", flush=True)

    print("[convert] DONE", flush=True)


if __name__ == "__main__":
    main()
