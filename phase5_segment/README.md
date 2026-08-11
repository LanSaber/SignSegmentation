# SpaMo Segmentation

Sign language video temporal segmentation using Optimal Transport alignment.

Two model variants are available:

| Variant | Config suffix | Alignment level | Key difference |
|---------|--------------|-----------------|----------------|
| **Word** (`_word`) | `*_word.yaml` | Word-level | Subword tokens aggregated to words via attention pooling, then OT alignment at word granularity |
| **Single** (`_single`) | `*_single.yaml` | Subword token-level | No token aggregation; OT at subword level + word continuity loss to keep same-word tokens contiguous |

Both produce per-word temporal segments `[orig_start, orig_end)`. The inference scripts auto-detect which variant is loaded.

---

## Machine & External Data Paths

This repo contains **all code**. Only data files (features, annotations, checkpoints, model cache, conda envs) live on the servers.

| Resource | Machine | Path |
|----------|---------|------|
| This repo | 10.224.36.127 | `/home/nyuair/junyi/spamo_segement/` |
| HuggingFace model cache | 10.224.36.127 | `/home/nyuair/junyi/code/SpaMo_phoenix/cache` |
| H2S annotations | 10.224.36.127 | `/home/nyuair/junyi/code/SpaMo_h2s/preprocess/how2sign/` |
| H2S spatial features | 10.224.36.127 | `/home/nyuair/junyi/code/SpaMo_h2s/assets/how2sign/spa_features/clip-vit-large-patch14_feat_How2Sign/` |
| OpenASL annotations | 10.224.36.127 | `/home/nyuair/junyi/code/SpaMo_openasl/assets/openasl/label/` |
| OpenASL spatial features | 10.224.36.127 | `/home/nyuair/junyi/code/SpaMo_openasl/assets/openasl/clip-vit-large-patch14_openasl/` |
| OpenASL aug sentence features | 10.224.36.127 | `/home/nyuair/junyi/code/SpaMo_openasl/assets/openasl/sentence_features_ordered/` |
| H2S training data & checkpoints | 10.224.36.186 | `~/junyi/SpaMo_h2s/` |
| OpenASL training data & checkpoints | 10.224.36.118 | `/media/chatsign/data-002/junyi/SpaMo_openasl/` |

---

## Repository Structure

```
.
├── main.py                              # Training entry point (supports H2S + OpenASL)
├── dataset/
│   ├── datamodule.py                    # PyTorch Lightning DataModule
│   ├── how2sign.py                      # How2Sign dataset loader
│   ├── openasl.py                       # OpenASL dataset loader
│   ├── openasl_mixdata.py               # OpenASL + augmented data loader
│   ├── csl_daily.py                     # CSL-Daily dataset loader
│   ├── p14t.py                          # Phoenix14T dataset loader
│   └── pt_video_dataset.py              # Video dataset loader
├── spamo/
│   ├── t5_slt_null_..._contrastive_padding_word.py   # Word-level model
│   ├── ot_sinkhorn_..._contrastive_padding_word.py    # Word-level OT
│   ├── t5_slt_null_..._contrastive_padding.py         # Token-level model (reference)
│   ├── ot_sinkhorn_..._contrastive_padding.py         # Token-level OT (reference)
│   ├── t5_slt_null_..._contrastive_padding_single.py  # Single-scale model variant
│   ├── ot_sinkhorn_..._contrastive_padding_single.py  # Single-scale OT variant
│   ├── t5_slt_null_noglobal_order_windownomean.py     # Base model (no contrastive)
│   ├── ot_sinkhorn_null_noglobal_order_windownomean.py # Base OT (no contrastive)
│   ├── t5_slt.py                        # Base T5 SLT model
│   ├── tconv.py                         # AttentionTemporalConv
│   ├── asb.py                           # Adaptive Spatial Bridge
│   ├── mm_projector.py                  # Multimodal projector
│   ├── clip_loss.py                     # CLIP contrastive loss
│   ├── lr_scheduler.py                  # Learning rate scheduler
│   ├── callbacks.py                     # Training callbacks (SetupCallback)
│   └── constants.py                     # Constants and mappings
├── utils/
│   ├── helpers.py                       # instantiate_from_config, etc.
│   ├── s2wrapper.py                     # S2-Wrapping multi-scale feature extraction
│   └── evaluate.py                      # Evaluation metrics
├── configs/
│   ├── how2sign_contrastive_word.yaml         # H2S word-level config
│   ├── how2sign_contrastive_single.yaml       # H2S single (no-agg) config
│   ├── how2sign_aug2x_word.yaml               # H2S word-level + 2x augmentation
│   ├── how2sign_contrastive.yaml              # H2S token-level (reference)
│   ├── openasl_contrastive_mixdata_word.yaml  # OpenASL word-level + mixdata
│   └── openasl_contrastive_word.yaml          # OpenASL word-level (standard)
├── scripts/
│   ├── visualize_alignment.py           # Alignment heatmap visualization
│   ├── segment_alignment.py             # Greedy temporal segmentation
│   ├── extract_features/                # CLIP-ViT spatial feature extraction
│   │   ├── vit_extract_feature.py       # Core: annotation-based extraction
│   │   ├── extract_clip_from_mp4.py     # Direct MP4→features, single GPU
│   │   └── extract_clip_fast.py         # HPC: bf16 + SLURM array job sharding
│   ├── preprocess/                      # Annotation generation
│   │   ├── export_how2sign_sentences.py      # Step 0a (H2S): dump unique sentences for external repo
│   │   ├── convert_how2sign_annotations.py   # Step 1  (H2S): CSV + pseudo-gloss JSON → *_info_ml.npy
│   │   ├── export_openasl_sentences.py       # Step 0a (OpenASL): dump unique sentences for external repo
│   │   └── generate_openasl_labels.py        # Step 1  (OpenASL): filter TSV + inject pseudo-gloss + splits
│   └── augmentation/                    # Data augmentation (Section B)
│       ├── augment_h2s.py               # H2S: copy features + shuffle text
│       ├── augment_h2s_anno.py          # H2S: annotation-only augmentation
│       └── generate_openasl_sentence_features.py  # OpenASL: word→sentence synthesis
└── README.md
```

---

## Section A: Main Pipeline (Preprocessing → Feature Extraction → Training → Segmentation)

### Pipeline at a glance

A new checkout runs end-to-end in this exact order. Each row lists the script, what it reads, and what it writes. Every arrow is a file on disk — nothing is kept in memory or on a server.

**How2Sign**

| # | Script | Reads | Writes |
|---|--------|-------|--------|
| 0a | `scripts/preprocess/export_how2sign_sentences.py` | `how2sign_{train,val,test}.csv` | `data/pseudo_gloss/how2sign_sentences.txt` (unique sentences, one per line, all splits merged) |
| 0b | `scripts/preprocess/run_external_pseudo_gloss.py` | `how2sign_sentences.txt` + **external** `junyi/pseudo-gloss-English` | `data/pseudo_gloss/how2sign.json`  (flat `{sentence: "space-joined pseudo-gloss"}` mapping — the single file interface between the two repos) |
| 1 | `scripts/preprocess/convert_how2sign_annotations.py` `--pseudo_gloss_json how2sign.json` | CSVs + `how2sign.json` | `{train,val,test}_info_ml.npy` (each entry's `text` = pseudo-gloss, `original_text` = raw English) |
| 2 | `scripts/extract_features/vit_extract_feature.py` | `*_info_ml.npy` + source videos | `clip-vit-large-patch14_feat_How2Sign/{train,dev,test}/{fileid}_s2wrapping.npy` `[T, 2048]` |
| 3 | `main.py` | `*_info_ml.npy` (reads `text`) + CLIP features | training checkpoints under `logs/<run>/checkpoints/` |
| 4 | `scripts/segment_alignment.py` | same `*_info_ml.npy` (same `text` column) + same features + checkpoint | `outputs/segmentation/segmentation_log.{json,txt}` |

**OpenASL**

| # | Script | Reads | Writes |
|---|--------|-------|--------|
| 0a | `scripts/preprocess/export_openasl_sentences.py` | master `openasl-v1.0.tsv` | `data/pseudo_gloss/openasl_sentences.txt` |
| 0b | `scripts/preprocess/run_external_pseudo_gloss.py` | `openasl_sentences.txt` + external repo | `data/pseudo_gloss/openasl.json` (same flat schema) |
| 1 | `scripts/preprocess/generate_openasl_labels.py` `--pseudo_gloss_json openasl.json` (**required**) | master TSV + `openasl.json` + feature dir | `openasl-v1.0-{train,val,test}.tsv` with a `tokenized-text` column holding pseudo-gloss |
| 2 | `scripts/extract_features/extract_clip_from_mp4.py` (or equivalent) | source videos | flat `clip-vit-large-patch14_openasl/{vid}_s2wrapping.npy` |
| 3 | `main.py` | split TSVs (reads `tokenized-text`) + features | checkpoints |
| 4 | `scripts/segment_alignment.py` | same split TSV + features + checkpoint | segmentation log |

The **only** state that crosses the boundary between the two repos is the `data/pseudo_gloss/{how2sign,openasl}.json` file produced in step 0b. Every downstream stage reads the same column out of the same annotation file that training read — which is why train and inference are locked to byte-identical text regardless of `--mode train/val/test`.

### Step 0: Generate Pseudo-Gloss (via external repo)

The model's text input is **pseudo-gloss**: a simplified version of English that keeps only content words (nouns, verbs, adjectives, adverbs, pronouns, numerals, proper nouns) and drops function words (articles, prepositions, auxiliaries, conjunctions, etc.). This approximates sign-language gloss notation without requiring hand annotation, and it matters because function words have no sign-gesture counterpart — feeding them to the OT alignment hurts both quality and interpretability.

```
Original English:  "The cat is sitting on the mat"
Pseudo-gloss:      "cat sit mat"
```

Pseudo-gloss **generation itself lives in a separate repo** — `junyi/pseudo-gloss-English` — so it can be maintained independently of this training codebase. This repo consumes its output via a single, stable file interface.

#### The external repo

`junyi/pseudo-gloss-English` provides three entry points:

| Entry point | What it does | Native output |
|-------------|--------------|---------------|
| `combined_pipeline.py` (**recommended**) | ASL multi-word phrase merging + SpaCy POS filter (keeps NOUN/VERB/ADJ/ADV/NUM/PRON/PROPN) | Library function `process_sentences(list[str]) → dict[str, list[str]]` — in-memory only, no CLI file output |
| `pseudo_gloss_en.py` | POS filter only, no phrase merging | Pickle dict `{sentence: [word_list]}`, hardcoded paths |
| `asl_gloss_seprate/asl_gloss_extract.py` | Vocabulary matching only (no POS filter) | JSON with `glosses/descriptions/vocab/...` schema |

None of them natively emits the flat JSON this repo wants. That's why we go through a thin bridge — see below.

#### The file interface

The single artifact that flows between the two repos is a JSON file:

```json
{
  "The cat is sitting on the mat": "cat sit mat",
  "Another original sentence ...":  "pseudo gloss words ...",
  ...
}
```

- **Key**: the original English sentence, byte-for-byte the same string as the source (whitespace-stripped).
- **Value**: the pseudo-gloss, words joined by single spaces.
- One entry per unique sentence.

Suggested locations (create the `data/` dir if missing):
- How2Sign: `data/pseudo_gloss/how2sign.json`
- OpenASL:  `data/pseudo_gloss/openasl.json`

Nothing else in the repo reads, writes, or caches pseudo-gloss — the JSON is the one and only source of truth.

#### Prerequisites

You need a local clone of `junyi/pseudo-gloss-English` and the SpaCy English model:

```bash
git clone <junyi/pseudo-gloss-English repo URL> ~/junyi/pseudo-gloss-English
pip install spacy pandas tqdm
python -m spacy download en_core_web_sm
```

The clone path is supplied to the bridge script via `--pseudo_gloss_repo`; it does not need to live next to this repo.

#### Workflow — How2Sign

1. **Export the unique sentences** from the How2Sign CSVs:
   ```bash
   cd /home/nyuair/junyi/spamo_segement
   conda activate spamo
   python scripts/preprocess/export_how2sign_sentences.py \
       --source_dir /home/nyuair/junyi/code/SpaMo_h2s/preprocess/how2sign \
       --output data/pseudo_gloss/how2sign_sentences.txt
   ```
   This writes one unique sentence per line, deduplicated across `how2sign_{train,val,test}.csv`. It does **not** touch any existing annotation files.

2. **Run the bridge** to invoke the external repo and produce the JSON:
   ```bash
   python scripts/preprocess/run_external_pseudo_gloss.py \
       --pseudo_gloss_repo ~/junyi/pseudo-gloss-English \
       --input  data/pseudo_gloss/how2sign_sentences.txt \
       --output data/pseudo_gloss/how2sign.json \
       --mode combined
   ```
   The bridge imports `combined_pipeline.process_sentences` from the external repo, feeds it the sentences, and writes `{sentence: "space-joined gloss"}` JSON. All filtering and phrase-merging logic lives in the external repo — the bridge is pure I/O glue.

   Mode options:
   - `--mode combined` (default): ASL phrase merging + POS filter. Recommended because multi-word signs (e.g. `new york` → `NEW_YORK`) become single word-alignment units.
   - `--mode pos_only`: POS filter only (no phrase merging). Closer to what `pseudo_gloss_en.py` produces.

   > Cold-start note: the external repo's `GlossVocab` runs spacy lemmatisation on every entry in `gloss.csv` (~25K words) during initialisation, which takes a couple of minutes before any of your sentences are processed. After that, per-sentence processing is fast. For a real How2Sign run you pay this cost once.

3. Continue to **Step 1** below. `convert_how2sign_annotations.py` will consume the JSON and bake the pseudo-gloss into the `.npy` files.

#### Workflow — OpenASL

Identical pattern:

1. Export the unique sentences:
   ```bash
   python scripts/preprocess/export_openasl_sentences.py \
       --label_path /home/nyuair/junyi/code/SpaMo_openasl/assets/openasl/label/openasl-v1.0.tsv \
       --output data/pseudo_gloss/openasl_sentences.txt
   ```

2. Run the bridge:
   ```bash
   python scripts/preprocess/run_external_pseudo_gloss.py \
       --pseudo_gloss_repo ~/junyi/pseudo-gloss-English \
       --input  data/pseudo_gloss/openasl_sentences.txt \
       --output data/pseudo_gloss/openasl.json \
       --mode combined
   ```

3. Continue to **Step 1** below. `generate_openasl_labels.py` will consume the JSON and emit a `tokenized-text` column in the split TSVs.

#### How pseudo-gloss enters training and inference

There is exactly one code path for both:

- **Step 1** writes the pseudo-gloss into the `.npy` / `.tsv` annotation files — into `text` for How2Sign and into the `tokenized-text` column for OpenASL. The raw English is preserved in `original_text` / `raw-text` for logging only.
- **Training** (`main.py` → `dataset/how2sign.py`, `dataset/openasl.py`): the dataset `__getitem__` reads that exact column as its `text` field, which goes straight to `t5_tokenizer(...)` in the model's `prepare_inputs` / `visual_textual_align` paths. There is no runtime pseudo-gloss conversion anywhere.
- **Inference / segmentation** (`scripts/segment_alignment.py`): `load_annotations()` opens the same annotation file — `.npy` for How2Sign, `.tsv` for OpenASL — and reads the same column training saw. For OpenASL it also knows the feature layout is flat (no `train/dev/test` subdirs). The greedy OT alignment therefore sees byte-identical input to what training saw, whether you pass `--mode train`, `--mode val`, or `--mode test`.

As long as Step 1 is run with `--pseudo_gloss_json`, train and inference cannot diverge — they read the same field out of the same file. For OpenASL the flag is required; for How2Sign it is currently optional only as a legacy fallback (raw-English mode), and using it is strongly recommended.

> **Ad-hoc inference on a brand-new English sentence** that is not in the CSV / TSV: run that sentence through the external pseudo-gloss repo, splice the resulting gloss into a new annotation entry (or swap the `text` field of an existing one), and re-run `segment_alignment.py`. Do **not** feed raw English into `segment_alignment.py` by hand — it would hit the word-level T5 tokenizer with function words the model has never aligned to any frames.

#### Pseudo-gloss and data augmentation (Section B)

Pseudo-gloss is also the basis for the augmentation pipelines in Section B:

- **How2Sign (B.1)** shuffles pseudo-gloss word order to create `_01` augmented samples. Because the augmentation scripts just read the `text` field in the annotation file, they automatically see pseudo-gloss once Step 0/Step 1 are in place — no additional wiring needed.
- **OpenASL (B.2)** concatenates word-level sign videos by matching pseudo-gloss words to a sign vocabulary via lemmatisation. This only makes sense when `text` holds pseudo-gloss; raw English would include function words that have no sign video.

### Step 1: Generate Annotation Files (consumes the pseudo-gloss JSON from Step 0)

#### How2Sign

```bash
cd /home/nyuair/junyi/spamo_segement
conda activate spamo

python scripts/preprocess/convert_how2sign_annotations.py \
    --source_dir /home/nyuair/junyi/code/SpaMo_h2s/preprocess/how2sign \
    --output_dir /home/nyuair/junyi/code/SpaMo_h2s/preprocess/how2sign \
    --pseudo_gloss_json data/pseudo_gloss/how2sign.json
```

- With `--pseudo_gloss_json`: the script looks up every CSV `SENTENCE` in the JSON and writes the pseudo-gloss into `text`. The raw sentence is kept in `original_text`. If any sentence is missing from the JSON, the script aborts (strict by default). Pass `--allow_missing_pseudo_gloss` to fall back to the raw English on misses and continue with a warning.
- Without `--pseudo_gloss_json`: the script writes raw English into `text` — this is the legacy behaviour and will **not** match the pseudo-gloss training regime.

**Output**: `{train,val,test}_info_ml.npy`, each entry containing
- `fileid`, `folder`: sentence identifier (matches video / feature filenames)
- `text`: pseudo-gloss (or raw English if Step 0 was skipped)
- `original_text`: raw English sentence (for logging)
- `start`, `end`: temporal boundaries
- `video_name`: source video filename

The training loader (`dataset/how2sign.py`) and the inference script (`scripts/segment_alignment.py`) both read `text` out of these files, so they are locked to the same string.

#### OpenASL

```bash
python scripts/preprocess/generate_openasl_labels.py \
    --label_path   /home/nyuair/junyi/code/SpaMo_openasl/assets/openasl/label/openasl-v1.0.tsv \
    --feature_dir  /home/nyuair/junyi/code/SpaMo_openasl/assets/openasl/clip-vit-large-patch14_openasl \
    --output_dir   /home/nyuair/junyi/code/SpaMo_openasl/assets/openasl/label \
    --pseudo_gloss_json data/pseudo_gloss/openasl.json
```

`--pseudo_gloss_json` is **required** on this script. The OpenASL pipeline is locked to pseudo-gloss end-to-end: the script looks up every row's `raw-text` in the JSON and (over)writes a `tokenized-text` column with the pseudo-gloss before splitting. Strict by default; `--allow_missing_pseudo_gloss` falls back to `raw-text` on individual sentence misses but still keeps the column.

**Output**: `openasl-v1.0-{train,val,test}.tsv` with (at least) columns
- `vid`: video identifier
- `raw-text`: original English (kept for logging)
- `tokenized-text`: **pseudo-gloss** — the column `dataset/openasl.py` reads as `text`.

`dataset/openasl.py` and `dataset/openasl_mixdata.py` now **enforce** the presence of `tokenized-text` at construction time: if the column is missing they raise a `KeyError` pointing you back at Step 1. There is no silent `raw-text` fallback any more — that was the original silent-mismatch bug.

### Step 2: Extract CLIP-ViT Spatial Features

Extract per-frame CLIP-ViT-Large features with S2-Wrapping multi-scale (output: 2048-dim per frame).

All scripts are in `scripts/extract_features/` and should be run from the **repo root** with `spamo` conda env:

```bash
cd /home/nyuair/junyi/spamo_segement
conda activate spamo
```

#### Option A: Annotation-Based Extraction (How2Sign / Phoenix14T / CSL-Daily)

Reads annotation `.npy` files, loads videos by path, extracts features per sample:

```bash
python scripts/extract_features/vit_extract_feature.py \
    --anno_root /home/nyuair/junyi/code/SpaMo_h2s/preprocess/how2sign \
    --video_root /path/to/how2sign/videos \
    --save_dir /home/nyuair/junyi/code/SpaMo_h2s/assets/how2sign/spa_features \
    --s2_mode s2wrapping --scales 1 2 \
    --batch_size 32 --device cuda:0 \
    --splits train val test \
    --skip_existing
```

Key arguments:
| Arg | Description |
|-----|-------------|
| `--anno_root` | Directory containing `{split}_info.npy` or `{split}_info_ml.npy` |
| `--video_root` | Root directory of source videos/frames |
| `--save_dir` | Output root (creates `clip-vit-large-patch14_feat_{Dataset}/{split}/`) |
| `--s2_mode s2wrapping` | Enable S2-Wrapping multi-scale (2048-dim output) |
| `--scales 1 2` | Scale factors for S2-Wrapping |
| `--skip_existing` | Resume-safe: skip already extracted files |
| `--splits` | Which splits to process (default: train dev test) |
| `--projector_path` | Optional: apply a learned linear projector after extraction |

**Output**: `{save_dir}/clip-vit-large-patch14_feat_{Dataset}/{split}/{fileid}_s2wrapping.npy`
- Shape: `[T, 2048]` (T = number of frames, 2048 from S2-Wrapping with scales [1,2])

#### Option B: Direct MP4 Extraction (any dataset)

Extracts features from all `.mp4` files in a directory — no annotation files needed:

```bash
python scripts/extract_features/extract_clip_from_mp4.py \
    --video_dir /path/to/mp4_videos \
    --output_dir /path/to/output_features \
    --s2_mode s2wrapping --scales 1 2 \
    --batch_size 32 --device cuda:0 \
    --watch   # optional: keep monitoring for new files
```

**Output**: `{output_dir}/{video_stem}_s2wrapping.npy` per video.

Add `--watch` to continuously monitor the directory for new MP4 files (useful when generating augmented videos in parallel).

#### Option C: Fast Extraction with Multi-GPU Sharding (large-scale)

For large datasets, use bf16 + SLURM array job sharding:

```bash
# Single GPU
python scripts/extract_features/extract_clip_fast.py \
    --video_dir /path/to/videos --output_dir /path/to/features \
    --device cuda:0 --batch_size 64

# SLURM array job (e.g., 10 shards)
#SBATCH --array=0-9
python scripts/extract_features/extract_clip_fast.py \
    --video_dir /path/to/videos --output_dir /path/to/features \
    --shard_id ${SLURM_ARRAY_TASK_ID} --num_shards 10
```

#### Expected Output Directory Structure

After extraction, the features should be organized as:

```
# How2Sign
assets/how2sign/spa_features/clip-vit-large-patch14_feat_How2Sign/
├── train/    # {fileid}_s2wrapping.npy (2048-dim)
├── dev/
└── test/

# OpenASL
assets/openasl/clip-vit-large-patch14_openasl/
├── {vid}_s2wrapping.npy    # Flat directory, one file per video
└── ...
```

#### Performance Reference

On RTX A6000, S2-Wrapping (scales=[1,2]), ~50 frame video:
- Dedicated GPU: ~6.6 s/video
- Shared GPU: ~11 s/video
- VRAM: ~7 GB
- With bf16 (`extract_clip_fast.py`): ~3.3 s/video, ~3.5 GB VRAM

### Step 3: Data Verification

After Steps 1-2, verify the final data layout:

**How2Sign** (data on 10.224.36.127):
```
/home/nyuair/junyi/code/SpaMo_h2s/
├── preprocess/how2sign/
│   ├── train_info.npy / train_info_ml.npy
│   ├── val_info.npy / val_info_ml.npy
│   └── test_info.npy / test_info_ml.npy
└── assets/how2sign/spa_features/clip-vit-large-patch14_feat_How2Sign/
    ├── train/   # {fileid}_s2wrapping.npy [T, 2048]
    ├── dev/
    └── test/
```

**OpenASL** (data on 10.224.36.127):
```
/home/nyuair/junyi/code/SpaMo_openasl/
├── assets/openasl/
│   ├── label/
│   │   ├── openasl-v1.0-train.tsv
│   │   ├── openasl-v1.0-val.tsv
│   │   ├── openasl-v1.0-test.tsv
│   │   └── openasl-v1.0-train_aug.tsv  # Augmented (for mixdata, see Section B)
│   ├── clip-vit-large-patch14_openasl/  # {vid}_s2wrapping.npy [T, 2048]
│   └── sentence_features_ordered/       # Augmented features (for mixdata, see Section B)
```

### Step 4: Training

Training uses `main.py` in this repo. Before running, update the `cache_dir` and data paths in the config YAML to match the target machine.

#### How2Sign (on nyuair@10.224.36.186)

```bash
ssh nyuair@10.224.36.186
cd ~/junyi/SpaMo_h2s
source ~/anaconda3/etc/profile.d/conda.sh
conda activate spamo

# ---- Word-level variant ----
PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=0 python main.py \
    --config configs/how2sign_contrastive_word.yaml -e bleu

# ---- Single (no-agg) variant ----
PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=0 python main.py \
    --config configs/how2sign_contrastive_single.yaml -e bleu

# ---- Word-level + 2x augmented data (see Section B) ----
PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=0 python main.py \
    --config configs/how2sign_aug2x_word.yaml -e bleu
```

> **Note**: `PYTHONNOUSERSITE=1` avoids user-site package interference. The
> previous `train_single.log` on 186 failed with `nohup: failed to run command
> 'python'` because conda was not activated — always run `conda activate spamo`
> first. If using nohup:
> ```bash
> nohup bash -c 'source ~/anaconda3/etc/profile.d/conda.sh && conda activate spamo && \
>     PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=0 python main.py \
>     --config configs/how2sign_contrastive_single.yaml -e bleu' \
>     > logs/train_single.log 2>&1 &
> ```

#### OpenASL (on chatsign@10.224.36.118)

```bash
ssh chatsign@10.224.36.118
cd <path-to-this-repo>   # Clone or sync this repo to 118
conda activate spamo

# Mixdata (original + augmented)
PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=0 python main.py --config configs/openasl_contrastive_mixdata_word.yaml

# Standard data only
PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=0 python main.py --config configs/openasl_contrastive_word.yaml
```

**Note**: Config YAML data paths need to be adjusted per machine. The configs in this repo use paths for 10.224.36.127 (segmentation) by default. For training on other machines, update `anno_root`, `feat_root`, `cache_dir`, etc. to match the local data locations.

**Training details:**
- Model: Flan-T5-XL with LoRA (r=16, alpha=32)
- Warmup: 40000 steps (contrastive + OT alignment only, T5 LoRA frozen)
- After warmup: combined loss (T5 seq2seq + contrastive + OT alignment)
- Precision: bf16, batch_size=6, accumulate_grad_batches=2
- Validation: every 2 epochs, best checkpoint saved by BLEU-4

**Checkpoints** are saved to `logs/<experiment>/checkpoints/`:
- `best_bleu4-epoch=XXXXX-step=XXXXXX-bleu4=XX.XX.ckpt`
- `last.ckpt`

### Step 5: Copy Checkpoint to This Machine

```bash
# Example: copy H2S checkpoint from 186
scp nyuair@10.224.36.186:~/junyi/SpaMo_h2s/logs/<experiment>/checkpoints/best_bleu4*.ckpt \
    /home/nyuair/junyi/spamo_segement/checkpoints/

# Example: copy OpenASL checkpoint from 118
scp chatsign@10.224.36.118:/media/chatsign/data-002/junyi/SpaMo_openasl/logs/<experiment>/checkpoints/best_bleu4*.ckpt \
    /home/nyuair/junyi/spamo_segement/checkpoints/
```

### Step 6: Run Segmentation (on this machine)

#### Alignment Visualization

Generates heatmap images showing frame-to-word alignment. The script **auto-detects** whether the checkpoint is a word or single model (via `hasattr(model, 'word_agg_query')`) and adjusts accordingly.

```bash
cd /home/nyuair/junyi/spamo_segement

# ---- Word-level model ----
python scripts/visualize_alignment.py \
    --ckpt checkpoints/best_bleu4_word.ckpt \
    --config configs/how2sign_contrastive_word.yaml \
    --mode val \
    --num_samples 5 \
    --output_dir outputs/alignment_vis_word

# ---- Single (no-agg) model ----
python scripts/visualize_alignment.py \
    --ckpt checkpoints/best_bleu4_single.ckpt \
    --config configs/how2sign_contrastive_single.yaml \
    --mode val \
    --num_samples 5 \
    --output_dir outputs/alignment_vis_single
```

Outputs per sample (PNG):
- `*_downsampled.png` — OT alignment heatmap (content words only)
- `*_original.png` — Frame-level alignment (after chain multiply with attn weights)
- `*_segmentation.png` — Temporal segmentation bar + heatmap
- `*_attn_pool.png` — Attention pooling weights

#### Temporal Segmentation

Runs selectable NULL-preserving or legacy forced segmentation and outputs structured logs. Same script for both model variants — pass the matching config and checkpoint.

```bash
# ---- Word-level model ----
python scripts/segment_alignment.py \
    --ckpt checkpoints/best_bleu4_word.ckpt \
    --config configs/how2sign_contrastive_word.yaml \
    --mode val \
    --num_samples 0 \
    --output_dir outputs/segmentation_word

# ---- Single (no-agg) model ----
python scripts/segment_alignment.py \
    --ckpt checkpoints/best_bleu4_single.ckpt \
    --config configs/how2sign_contrastive_single.yaml \
    --mode val \
    --num_samples 0 \
    --output_dir outputs/segmentation_single
```

- `--num_samples 0` — process ALL samples
- `--sample_indices 0,5,10` — process specific samples
- `--mode train/val/test` — which split to process
- `--decode_policy preserve_null` — default; decode full-resolution probabilities
  with explicit `[NULL]` intervals and no forced coverage
- `--word_confidence_threshold` / `--word_null_margin` — require sufficient
  evidence before a frame is assigned to a word (defaults 0 / 0)
- `--min_word_segment_frames` — turn shorter word runs into NULL (default 3)
- `--decode_policy fill_all` — legacy greedy decoder that forces every inferred
  frame into a word
- `--min_word_frames` / `--min_word_frames_fallback` / `--max_word_frames`
  / `--max_overlap_frames` — `fill_all` width budget (12 / 10 / 50 / 2)

`preserve_null` is intended for honest qualitative visualization. `fill_all`
is retained for downstream workflows that explicitly require a complete word
partition. A content token with no accepted frame run is listed under
`unaligned_tokens` instead of being forced onto its best available frame.

**Outputs:**
- `segmentation_log.json` — Machine-readable results
- `segmentation_log.txt` — Human-readable log

**JSON format (abridged `preserve_null` sample):**
```json
{
  "index": 0,
  "fileid": "-d5dN54tH2E_0-1-rgb_front",
  "text": "DRILL MOVEMENT HELP_YOU GOING WORK.",
  "content_tokens": ["drill", "movement", "help_you", "going", "work."],
  "decode_policy": "preserve_null",
  "decoder_params": {
    "word_confidence_threshold": 0.0,
    "word_null_margin": 0.0,
    "min_word_segment_frames": 3
  },
  "num_source_frames": 189,
  "num_orig_frames": 189,
  "num_inferred_frames": 189,
  "num_downsampled": 47,
  "null_ratio": 0.1702,
  "model_null_ratio": 0.1702,
  "decoded_null_ratio": 0.2222,
  "unaligned_tokens": [],
  "segments": [
    {
      "token": "[NULL]",
      "token_col": 0,
      "ds_start": -1,
      "ds_end": -1,
      "orig_start": 0,
      "orig_end": 6,
      "score": 0.6812,
      "is_null": true
    },
    {
      "token": "going",
      "token_col": 4,
      "ds_start": -1,
      "ds_end": -1,
      "orig_start": 6,
      "orig_end": 28,
      "score": 0.5931,
      "is_null": false
    }
  ]
}
```

`preserve_null` decodes directly at original-frame resolution, so `ds_start`
and `ds_end` are `-1`; its `orig_start` / `orig_end` ranges are authoritative.
`null_ratio` remains a backward-compatible alias for `model_null_ratio`, while
`decoded_null_ratio` reports the explicit NULL coverage in the emitted
segments.

With word-level model: each segment = one word (not subword). "unbelievable" → 1 segment (not 3).

#### Render Segmentation Videos

`scripts/render_segmentation_video.py` appends a timeline panel below each
original How2Sign video. The panel displays the current word or `[NULL]`,
every decoded interval, decoded NULL coverage, a frame-synchronised playhead,
and frame/time progress. Source video frames are not covered or cropped, and
audio is retained when present. Frames beyond `num_inferred_frames` are marked
`UNINFERRED` rather than being confused with model-predicted NULL.

```bash
python scripts/render_segmentation_video.py \
    --segmentation_json outputs/segmentation_single/segmentation_log.json \
    --video_root /media/cvpr/haomian/data/how2sign/sentence_level \
    --split test \
    --output_dir outputs/segmentation_single/rendered
```

Useful selection and safety options:

- `--fileid <id>` — render one file ID; repeat the option for multiple IDs
- `--indices 0,5,10` — render selected annotation indices
- `--limit 20` — render only the first 20 selected records
- `--strict_frame_count` — fail if the segmentation and MP4 frame counts differ
- `--overwrite` — replace existing rendered MP4s
- `--no_audio` — omit the source audio stream

The local How2Sign layout is resolved as
`<video_root>/<split>/rgb_front/raw_videos/<fileid>.mp4`. Frame rates are read
per video because the collection contains 24, 50, and 60 FPS files. If
segmentation was truncated by `max_frame_len`, the unmatched video tail remains
visible as gray on the timeline and a warning is printed.

### Step 7: Using Segmentation Results to Build Word-Level Video Corpus

After segmentation, each word gets a frame range `[orig_start, orig_end)` in the source video. These segments can be used to build/expand a word-level video corpus for downstream tasks like gloss-aware pretraining (`gloss_aware` repo).

#### 5.1 Verify Segmentation Quality

Before using segments as training data, **manually verify** a sample of results:

- Check that the frame boundaries make sense (the signer is actually performing the word)
- Check the `null_ratio` JSON field (soft model attention on the NULL
  column): values much above ~0.4 suggest the alignment did not
  converge well on that sample — the geometric timeline of the emitted
  segments still covers every frame (post-pass fills gaps), but the
  underlying OT distribution is diffuse and individual segment
  boundaries may be less reliable
- Check for words with very short segments (< 5 original frames) — may be unreliable
- Use `scripts/visualize_alignment.py` to generate heatmaps for visual inspection

**Recommendation**: If you already have word-level annotated videos (e.g., from ASL corpus), prioritize those over segmentation results. Use segmentation output as **supplementary data** to expand coverage for words that lack dedicated word-level videos.

#### 5.2 Extract Word-Level Videos from Segments

For each segment in `segmentation_log.json`:
```json
{
  "token": "going",
  "orig_start": 12,
  "orig_end": 45
}
```

Extract frames `[12, 45)` from the source video as a new word-level clip.

#### 5.3 Convert to gloss_aware Format

The `gloss_aware` repo expects:

**Pose files**: `{utterance_id}.pkl` containing either:
- **Pre-processed format** (preferred for ASL):
  ```python
  {"body": (T,9,3), "left": (T,21,3), "right": (T,21,3), "face_all": (T,18,3)}
  ```
  Coordinates normalized to [-1, 1], low-confidence points zeroed.
- **Raw RTMPose format**:
  ```python
  {"keypoints": (T,1,133,2), "scores": (T,1,133)}
  ```

**Annotation files**: `{dataset}/train.jsonl`, one JSON per line:
```json
{"utterance_id": "seg_going_00335_12_45", "video_path": "seg_going_00335_12_45.mp4", "tokens": ["going"], "token_ids": [42]}
```

**Vocabulary**: `vocab.json`:
```json
{"id_to_token": ["<blank>", "going", ...], "token_to_id": {"<blank>": 0, "going": 1, ...}}
```

**Processing pipeline for new segments:**
1. **Extract pose** from source video frames `[orig_start, orig_end)` using RTMPose
   - Or slice the existing full-video pose pickle if available
2. **Filter** low-confidence frames (`preprocess/filter_pose_pkls.py` in gloss_aware)
3. **Normalize** to body-part format (`preprocess/norm_cosign_unified.py` in gloss_aware)
4. **Name** the output: `seg_{word}_{fileid}_{orig_start}_{orig_end}.pkl`
5. **Create JSONL** annotation entries pointing to these files
6. **Build vocab** from all unique words

**File naming convention:**
```
# Pattern: seg_{word}_{source_fileid}_{start}_{end}.pkl
seg_going_-d5dN54tH2E_0-1-rgb_front_12_45.pkl
seg_work_-d5dN54tH2E_0-1-rgb_front_45_78.pkl
```

#### 5.4 Merge into Existing Corpus

Place the new pose files alongside existing word-level data:
```
dataset/asl/pose_format_clip/
├── 00335.pkl              # Existing word-level videos
├── 00336.pkl
├── seg_going_xxx_12_45.pkl  # New segments from SpaMo
├── seg_work_xxx_45_78.pkl
└── ...
```

Update the JSONL annotation to include the new entries, then retrain gloss-aware prototypes:
```bash
cd /home/nyuair/junyi/gloss_aware
python build_prototypes_asl_clip_nob2b.py --ckpt <pretrained_ckpt>
```

**Important**: Segmented data quality is lower than dedicated word-level recordings. Recommended strategy:
- **Primary**: Use existing word-level annotated videos (ASL corpus, WLASL)
- **Supplementary**: Add segmentation results for words not covered by existing data
- **Validation**: Always spot-check new segments before bulk insertion

### Segmentation Algorithm

#### Content Filtering

Words with no sign language gesture correspondence are excluded before segmentation:

| Excluded | Reason |
|----------|--------|
| `[NULL]` | OT null token (learnable sink for unmatched frames) |
| `.` `,` `!` `?` `:` `;` | Punctuation |
| `'` | Apostrophe |

Contractions like "don't" are kept as content words (they map to sign gestures).

#### Greedy Left-to-Right Segmentation

For each content word (in text order):
1. Among **remaining** (unassigned) downsampled frames, find frames where this word has the **highest probability** (argmax in re-normalized OT alignment)
2. Group those frames into **contiguous intervals**
3. Select the interval with the **highest total probability**
4. Mark those frames as used
5. Fallback: if no argmax frames found → single frame with highest probability

#### Mapping to Original Frames

Each downsampled interval `[m_start, m_end)` maps back to original frames via attention pooling weights:

```
agg[t] = sum_{m in [m_start, m_end)} attn_weights[m, t]
orig_range = { t : agg[t] >= max(agg) * 0.01 }
```

---

## Section B: Data Augmentation

Data augmentation is **optional** and separate from the main pipeline. Augmented data can improve training quality but is not required for basic operation.

Scripts are in `scripts/augmentation/`. They run **once** to generate augmented data, which is then used during training via separate configs.

### B.1: How2Sign Augmentation (Text Shuffling)

**Idea**: For each training video, create an augmented copy with shuffled pseudo-gloss word order. This doubles the training data (2x) and helps the OT alignment learn word-frame correspondence regardless of text order.

**Scripts:**
- `scripts/augmentation/augment_h2s.py` — Full pipeline: copy features with `_01` suffix + shuffle annotations
- `scripts/augmentation/augment_h2s_anno.py` — Annotation-only (if features are already copied)

**Process:**
1. For each `{fileid}_s2wrapping.npy` → copy to `{fileid}_01_s2wrapping.npy` (same features)
2. For each annotation entry → create `{fileid}_01` entry with shuffled word order in `text` field
3. Merge original + augmented into `preprocess/how2sign_aug2x/`

**Input paths** (hardcoded in script, edit before running):
```python
FEAT_ROOT = "/home/nyuair/118-data-003/spamo/how2sign/clip-vit-large-patch14_feat_How2Sign"
ANNO_ROOT = "/home/nyuair/junyi/code/SpaMo_h2s/preprocess/how2sign"
```

**Output:**
```
preprocess/how2sign_aug2x/
├── train_info.npy    # 2x entries (original + shuffled)
├── val_info.npy      # Same as original (no augmentation)
└── test_info.npy     # Same as original
```

**Usage:**
```bash
cd /home/nyuair/junyi/spamo_segement
python scripts/augmentation/augment_h2s.py
```

**To use in training:** Use config `how2sign_aug2x_word.yaml` which points train data to `preprocess/how2sign_aug2x`.

### B.2: OpenASL Augmentation (Word-Level Video Synthesis)

**Idea**: Generate synthetic sentence-level videos by concatenating word-level sign videos from an existing corpus. Each pseudo-gloss sentence is mapped to individual word videos → concatenated → temporally downsampled.

**Script:** `scripts/augmentation/generate_openasl_sentence_features.py`

**Process:**
1. Load 15,000 pseudo-gloss sentences from `extra_sentences_15000.tsv`
2. Build vocabulary from ASL word-level videos (Uni-Sign corpus)
3. For each sentence word, find matching video via lemmatization
4. Concatenate word-level CLIP features `[T_word, 2048]` sequentially
5. Downsample 10x along temporal axis
6. Save as `{idx}.npy`

**Input paths** (hardcoded in script, edit before running):
```python
# Word-level sign features (from Uni-Sign ASL corpus)
FEAT_DIR = "/home/nyuair/118-data-003/spamo/asl/features/clip-vit-large-patch14_asl"
# Sentence list
extra_sentences = "/home/nyuair/junyi/code/SpaMo_openasl/assets/openasl/extra_sentences_15000.tsv"
# Vocabulary mapping
train_jsonl = "/home/nyuair/junyi/unisign/Uni-Sign/data/ASL/train.jsonl"
```

**Output:**
```
assets/openasl/sentence_features_ordered/
├── 0.npy       # Shape: [T/10, 2048]
├── 1.npy
├── ...
└── 14900.npy

assets/openasl/label/openasl-v1.0-train_aug.tsv  # Augmented annotation TSV
assets/openasl/sentence_gloss_mapping.tsv          # Word→video mapping table
```

**Usage:**
```bash
cd /home/nyuair/junyi/spamo_segement
python scripts/augmentation/generate_openasl_sentence_features.py
```

**To use in training:** Use config `openasl_contrastive_mixdata_word.yaml` on the training machine. The `dataset.openasl_mixdata.OpenASL` dataset class detects entries with `aug_` prefix in fileid and loads features from `aug_feat_root` instead of `feat_root`.

---

## Architecture

```
Spatial Features [B, T, 2048]
        |
   spatio_proj (Linear 2048 -> 768)
        |
   AttentionTemporalConv (4x downsample, 2 layers)
        |                    \  attn_weights [B, M, T]
   visual_feat [B, M, 768]
        |
   fusion_proj (MLP 768 -> D_t5)
        |
   Tokenize text -> subword tokens [B, U]
        |
   Token-to-word mapping (SentencePiece '▁' boundary)
        |
   Attention pooling (learnable query) -> word embeddings [B, W, D_t5]
        |
   LocalAlignmentModule (Sinkhorn OT)
        |     \  alignment [B, M, W+1]   (col 0 = NULL, cols 1..W = words)
        |
   Greedy segmentation on downsampled frames
        |
   Map to original frames via attn_weights
        |
   Output: per-word [orig_start, orig_end) segments
```

## Model Variant Comparison

| Aspect | Token-level (base) | Word (`_word`) | Single (`_single`) |
|--------|-------------------|----------------|-------------------|
| Alignment unit | SentencePiece subword | Full word | SentencePiece subword |
| OT matrix | [B, M, U+1] | [B, M, W+1] | [B, M, U+1] |
| Token aggregation | None | Attention pooling (subwords → words) | None |
| Word continuity loss | No | No | Yes (`beta_word_cont`) |
| Contrastive loss | Per-token InfoNCE | Per-word position-aligned InfoNCE | Multi-positive (window vs same-word subtokens) |
| Windowing | U + 2 | W + 1 | W + 1 (word count) |
| Reordering | Token-level | Word-level | Token→word conversion, then word-level |
| Segment output | One per subword | One per word | One per word (via conversion) |
| "unbelievable" | 3 segments | 1 segment | 1 segment |
| Extra learnable params | -- | 2 attention query vectors | None |
