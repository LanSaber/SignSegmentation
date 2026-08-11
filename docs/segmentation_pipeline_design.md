# Sign segmentation pipeline design and runbook

Last updated: 2026-08-01

## 1. What this pipeline does

This project performs **label-conditioned temporal segmentation**. Given:

1. a frame-aligned visual feature sequence for a How2Sign sentence clip, and
2. the ordered pseudo-gloss words that are expected in that clip,

the model estimates frame-level support for the supplied pseudo-gloss words and
for a learned NULL class. Phase 5 now exposes two decoding policies:

- `preserve_null` (default) retains explicit NULL intervals and may leave
  unsupported pseudo-gloss words unaligned;
- `fill_all` retains the legacy forced-alignment behavior and fills the inferred
  timeline with word segments.

It is important not to interpret this as video-only sign discovery or sign
recognition. Phase 5 does not invent the gloss sequence from the video. It uses
the annotation `text` field as the target word sequence and aligns the video to
that sequence. If the supplied pseudo-gloss is wrong, incomplete, or in the
wrong order, the resulting boundaries can also be wrong.

The current local pipeline uses the exact `phase1_pseudo_gloss` field from the
SOKE How2Sign metadata and bbox ROI CLIP features from the local server.

```mermaid
flowchart LR
    M["SOKE manifests<br/>phase1_pseudo_gloss"]
    A["Legacy How2Sign annotations<br/>IDs, timing, raw English"]
    R["ROI archives<br/>variable regions per frame"]
    C["Validated Phase-4 annotations<br/>text = Phase-1 pseudo-gloss"]
    L["ROI adapter<br/>one 2048-D vector per frame"]
    T["Phase-4 alignment training<br/>LoRA + temporal pooling + Sinkhorn OT"]
    K["Checkpoint + saved merged config"]
    I["Phase-5 alignment inference<br/>frame-by-token probabilities"]
    N["preserve_null<br/>framewise word-or-NULL decoding"]
    F["fill_all<br/>legacy greedy forced decoding"]
    O["segmentation_log.json<br/>word, NULL, and unaligned results"]
    V["Rendered source video<br/>timeline + UNINFERRED tail"]

    M --> C
    A --> C
    R --> C
    C --> L
    R --> L
    L --> T
    C --> T
    T --> K
    K --> I
    C --> I
    R --> I
    I --> N
    I --> F
    N --> O
    F --> O
    O --> V
```

## 2. Local layout and sources of truth

The migrated project is rooted at:

```text
/media/cvpr/haomian/SignSegmentation
```

The important paths are:

| Purpose | Path |
|---|---|
| Phase-1 metadata | `/media/cvpr/haomian/data/SOKE_FLOW/how2sign_soke_upper_smplx/meta/manifest_{train,val,test}.jsonl` |
| ROI features | `/media/cvpr/zhewen/dataset/how2sign/bbox/orig_bboxes_c003_p12_loose/roi/{train,val,test}` |
| Exact Phase-1 annotations | `assets/annotations/how2sign_phase1_metadata/{train,val,test}_info_ml.npy` |
| Annotation audit | `assets/annotations/how2sign_phase1_metadata/conversion_summary.json` |
| Phase-4 training code | `phase4_seg_train/` |
| Phase-5 inference code | `phase5_segment/` |
| Python environment | `/media/cvpr/haomian/python_envs/signsegmentation/bin/python` |
| Hugging Face cache | `assets/hf_cache/` |

For a trained run, the **saved merged project config** under
`<run>/configs/*-project.yaml` is the inference source of truth. It contains the
model architecture, the effective warmup value, annotation root, feature root,
ROI format, pooling policy, and filename suffix that were actually used.

Do not use `phase5_segment/configs/local_roi_segment.yaml` for the exact
Phase-1 metadata experiment without changing its annotation root. That file
still points to `how2sign_aslgloss_full`. The saved config for the current
Phase-1 run points to `how2sign_phase1_metadata` and avoids this ambiguity.

The Phase-4 and Phase-5 copies of the current single-model implementation,
Sinkhorn module, temporal convolution, and ROI loader are byte-identical as of
this document. A checkpoint is loaded strictly, so these implementations must
remain architecture-compatible. After future code changes, compare the files
or copy the trained implementation into Phase 5 before inference.

## 3. Annotation construction

### 3.1 Input metadata schema

Each SOKE JSONL row contains, among other fields:

```json
{
  "name": "--7E2sU6zP4_10-5-rgb_front",
  "text": "And I call them decorative elements ...",
  "phase1_pseudo_gloss": "BASICALLY ELEMENT PAGE CALL MEAN ENRICH COLOR DECORATIVE BECAUSE",
  "phase1_pseudo_gloss_tokens": [
    "BASICALLY", "ELEMENT", "PAGE", "CALL", "MEAN",
    "ENRICH", "COLOR", "DECORATIVE", "BECAUSE"
  ],
  "phase1_pseudo_gloss_source": ".../phase1_pseudo_gloss/combined_pipeline.py"
}
```

The raw English is metadata `text`; the alignment target is
`phase1_pseudo_gloss`. These must not be swapped.

### 3.2 Conversion and validation

`phase4_seg_train/scripts/preprocess/convert_phase1_metadata_annotations.py`
joins each metadata row to the existing How2Sign annotation by clip name. It
then verifies all of the following before writing a separate output set:

- metadata names are unique;
- a legacy annotation exists for every metadata name;
- metadata raw English matches annotation `original_text`;
- `phase1_pseudo_gloss` equals the space-joined token list;
- the corresponding ROI feature archive exists;
- the source annotations and metadata are only read, never overwritten.

Rows with an empty Phase-1 label are excluded because the alignment objective
requires at least one target word. The generated sizes are:

| Split | Metadata rows | Written rows | Empty labels excluded |
|---|---:|---:|---:|
| train | 30,685 | 30,555 | 130 |
| val | 1,717 | 1,705 | 12 |
| test | 2,308 | 2,299 | 9 |

Rebuild the annotations with:

```bash
cd /media/cvpr/haomian/SignSegmentation

/media/cvpr/haomian/python_envs/signsegmentation/bin/python \
  phase4_seg_train/scripts/preprocess/convert_phase1_metadata_annotations.py \
  --metadata-dir /media/cvpr/haomian/data/SOKE_FLOW/how2sign_soke_upper_smplx/meta \
  --source-annotations /media/cvpr/haomian/SignSegmentation/assets/annotations/how2sign_aslgloss_full \
  --output-dir /media/cvpr/haomian/SignSegmentation/assets/annotations/how2sign_phase1_metadata \
  --feature-root /media/cvpr/zhewen/dataset/how2sign/bbox/orig_bboxes_c003_p12_loose/roi
```

The Phase-4 annotation entry stores the supplied label in `text`, retains raw
English in `original_text`, and includes the Phase-1 token list and provenance.
The dataset loader normalizes non-empty `text` by appending a final period in
memory. The training model lowercases it before tokenization.

## 4. ROI feature adapter

An ROI `.npz` archive does not initially contain one row per video frame. It
contains one row per detected face/hand region, including:

- `features`: `[N_regions, 2048]` CLIP features;
- `frame_index`: one-based frame number for each region;
- optional `score`: detector confidence;
- optional `box_geom`: its first dimension provides the original frame count.

`dataset/roi_features.py` restores a frame sequence `[T, 2048]`:

1. convert `frame_index` from one-based to zero-based;
2. mean-pool all ROI rows belonging to the same frame;
3. fill a frame with no ROI using the nearest valid frame;
4. preserve the original timeline length using `box_geom` when available.

The active settings are:

```yaml
feature_format: roi_npz
roi_pooling: mean
roi_missing_frame_policy: nearest
spatial_postfix: _s2wrapping_bbox_roi
```

Thus a clip named `X` resolves to:

```text
<feat_root>/<split>/X_s2wrapping_bbox_roi.npz
```

Validation probes `dev/` first and falls back to `val/`. The current local ROI
tree uses `val/`.

## 5. Phase-4 training design

### 5.1 Model data flow

The active model is the `single` variant:

```text
spamo.t5_slt_null_noglobal_order_windownomean_contrastive_padding_single.FlanT5SLT
```

For one clip, the forward path is:

1. ROI frame sequence `[T, 2048]`.
2. Spatial projection from 2048 to 768 dimensions.
3. `AttentionTemporalConv`, normally downsampling by four, produces
   `[M, 768]` and attention weights `[M, T]`.
4. Fusion projection maps visual features to the Flan-T5 embedding dimension.
5. Flan-T5 tokenizes and embeds the supplied pseudo-gloss.
6. Sinkhorn optimal transport aligns downsampled frames to subword tokens plus
   a learnable NULL column.
7. Subword alignment is converted to word alignment for reordering and later
   segmentation.

The main architectural values are:

| Setting | Value |
|---|---:|
| Base language model | `google/flan-t5-xl` |
| Tuning | LoRA, rank 16, alpha 32, dropout 0.1 |
| ROI input dimension | 2048 |
| Intermediate visual dimension | 768 |
| Temporal downsampling | 4 |
| Attention heads/window | 4 / 8 |
| Maximum input frames | 512 |
| Maximum target length | 64 |
| Precision | bfloat16 |

### 5.2 Objectives and schedule

The alignment training combines:

- local Sinkhorn OT loss with a NULL sink;
- temporal total-variation and target-NULL regularization;
- word-continuity loss for subtokens belonging to the same word;
- multi-positive position contrastive loss;
- Flan-T5 sequence-to-sequence loss after warmup.

For the current 30,555-row dataset and effective batch 128, startup
automatically changed `warm_up_steps` from the generic 40,000 value to 3,819.
Before that step, training emphasizes alignment/contrastive objectives. After
it, the sequence-to-sequence component becomes active, so the displayed total
loss can jump and is not directly comparable across the transition.

The OT entropy parameter anneals from 0.10 to 0.06 over 40 epochs. Phase-5
model loading uses the configured end value for inference rather than
restarting at the initial training value.

### 5.3 Distributed batch and checkpoint policy

The stable Slurm layout is:

```text
32 samples/GPU x 2 GPUs x 2 gradient-accumulation steps = effective batch 128
```

It uses two nodes with one GPU and one DDP rank per node. Validation runs every
two epochs. Checkpoint callbacks keep:

- one best `val/bleu4` checkpoint;
- one best `val/loss` checkpoint;
- one latest checkpoint, written at every completed epoch.

Checkpoint files are about 5.8 GB. Lightning may version the latest name, for
example `last-v1.ckpt`, so consumers should inspect the directory rather than
assume the file is always named `last.ckpt`. For segmentation, prefer the best
BLEU-4 checkpoint unless an experiment specifically calls for the latest state.

## 6. Starting and monitoring training

The Phase-1 experiment is launched from Slurm, not directly on a login node:

```bash
cd /media/cvpr/haomian/SignSegmentation
sbatch phase4_seg_train/slurm_train_phase1_metadata_2gpu.sbatch
```

The submission script merges:

```text
phase4_seg_train/configs/local_roi_train.yaml
phase4_seg_train/configs/local_roi_phase1_metadata_2gpu.yaml
```

It starts a fresh Phase-4 model; it does not resume the older ROI experiment.
It also gives the run a separate name, preserving earlier checkpoints.

Typical monitoring commands are:

```bash
squeue -j <job-id> -o '%.18i %.24j %.10T %.12M %.6D %R'

tail -f \
  /media/cvpr/haomian/SignSegmentation/phase4_seg_train/logs/slurm-signseg-p1meta-<job-id>.out

find \
  /media/cvpr/haomian/SignSegmentation/phase4_seg_train/logs/<run>/checkpoints \
  -maxdepth 1 -type f -printf '%TY-%Tm-%Td %TH:%TM %f\n' | sort
```

As an operational snapshot, job `140850` was still running on 2026-08-01. Its
run directory is:

```text
phase4_seg_train/logs/2026-07-30T00-30-35_local_roi_phase1_metadata
```

At the time of this document, the retained best BLEU-4 checkpoint was epoch 91
with BLEU-4 26.43. This is a changing run-time fact, not a hard-coded pipeline
dependency; inspect the checkpoint directory again before full inference.

## 7. Phase-5 segmentation design

### 7.1 Model loading and shared alignment

`phase5_segment/scripts/segment_alignment.py` loads the checkpoint strictly and
uses the saved Phase-4 project config. For each annotation it:

1. loads and pools the ROI sequence exactly as in training;
2. records the full feature length as `num_source_frames`;
3. truncates the model input to `max_frame_len` when necessary;
4. computes temporally pooled features and `[M, T]` attention weights;
5. computes Sinkhorn alignment `[M, W+1]`, where column zero is NULL;
6. maps the alignment back to original-frame resolution;
7. builds a content mask that excludes NULL, EOS, and standalone punctuation;
8. applies the selected decoding policy.

The shared model output includes downsampled word alignment and temporal
attention. `preserve_null` uses their reconstructed original-frame
probabilities, while `fill_all` operates on the downsampled alignment before
mapping selected intervals back through attention. In both cases token columns
come from the supplied Phase-1 pseudo-gloss; they are not words recognized
freely from the video.

### 7.2 Default `preserve_null` decoder

`phase5_segment/scripts/segmentation_decoding.py` implements the default decoder
without Torch dependencies so it can be tested independently. At every inferred
original frame it compares column zero with the best eligible content-word
column. A word wins only when both conditions hold:

```text
best_word_probability >= word_confidence_threshold
best_word_probability > null_probability + word_null_margin
```

The strict second comparison means ties resolve to NULL. Runs of a word shorter
than `min_word_segment_frames` are then converted to NULL; words are never grown
into neighboring frames. The defaults are:

| Parameter | Default | Meaning |
|---|---:|---|
| `word_confidence_threshold` | 0.0 | Minimum probability required for a word |
| `word_null_margin` | 0.0 | Required advantage over NULL |
| `min_word_segment_frames` | 3 | Shorter word runs become NULL |

Contiguous equal assignments become timeline-ordered half-open segments. NULL
segments use `token_col: 0`, `token: "[NULL]"`, and `is_null: true`. Because
this policy decodes at original-frame resolution, `ds_start` and `ds_end` are
`-1`; `orig_start` and `orig_end` are authoritative. A token column that wins no
accepted run is reported in `unaligned_tokens` instead of being forced onto a
frame.

This policy preserves what the decoder actually predicts, but it does not
enforce monotonicity, one contiguous interval per word, or complete transcript
coverage. The same word can appear in multiple disjoint runs, and a poorly
calibrated model can repeatedly select one token over much of a sequence.

### 7.3 Legacy `fill_all` decoder

`--decode_policy fill_all` retains the previous greedy forced decoder. It
iterates through content words in label order, searches all still-available
downsampled frames for the best contiguous argmax interval, and falls back to a
highest-probability available frame when necessary. It does **not** enforce a
hard monotonic constraint that word `i + 1` occurs after word `i`.

The selected intervals are mapped through temporal attention and then use the
legacy boundary controls:

| Parameter | Default | Meaning |
|---|---:|---|
| `min_word_frames` | 12 | Soft target width |
| `min_word_frames_fallback` | 10 | Hard packing floor |
| `max_word_frames` | 50 | Initial hard ceiling |
| `max_overlap_frames` | 2 | Pairwise overlap budget |

A final gap-filling pass expands adjacent word segments to cover every inferred
frame. This deliberately absorbs model-NULL or idle regions into neighboring
words. Consequently, `decoded_null_ratio` is normally zero, final segments can
exceed `max_word_frames` after gap filling, and complete geometric coverage does
not imply reliable semantic boundaries. `fill_all` segments remain in label
order; sort them by `orig_start` for timeline consumers.

### 7.4 Source, inferred, NULL, and UNINFERRED frames

Inference still takes only the first `max_frame_len` frames, currently 512, when
a feature sequence is longer. The output now distinguishes:

- `num_source_frames`: full ROI feature sequence length before truncation;
- `num_inferred_frames`: number of frames actually passed to the model;
- `num_orig_frames`: backward-compatible alias for `num_inferred_frames`.

Both decoders clamp emitted segments to `num_inferred_frames`; the legacy gap
filler no longer extends a word into a truncated tail. The video renderer shows
frames after `num_inferred_frames` with a dark-gray `UNINFERRED` timeline. This
state is different from `[NULL]`: NULL is a model-supported decoding result,
whereas UNINFERRED means no model prediction was made.

For complete long-video inference, use a larger supported training/inference
limit or implement overlapping sliding windows with boundary reconciliation.
The current renderer prevents misleading tail labels but does not remove the
512-frame model limit.

## 8. Running segmentation on the cluster

### 8.1 Select a stable checkpoint and matching config

Wait for a checkpoint write to finish before using it. For the current run:

```bash
ROOT=/media/cvpr/haomian/SignSegmentation
RUN="$ROOT/phase4_seg_train/logs/2026-07-30T00-30-35_local_roi_phase1_metadata"
PYTHON=/media/cvpr/haomian/python_envs/signsegmentation/bin/python

CONFIG="$RUN/configs/2026-07-30T00-30-35-project.yaml"
CKPT="$(find "$RUN/checkpoints" -maxdepth 1 -type f \
  -name 'best_bleu4-*.ckpt' -print -quit)"

test -f "$CONFIG"
test -f "$CKPT"
```

Because the best checkpoint can be replaced while training improves, use a
stable copy or wait for training to finish before a long full-split inference
job.

### 8.2 Smoke test ten validation clips

Request a GPU through Slurm; do not run this workload directly on the login
node:

```bash
cd "$ROOT"

srun --partition=spark --nodes=1 --ntasks=1 --cpus-per-task=8 \
  --mem=100G --gres=gpu:1 --job-name=signseg-smoke \
  env PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  "$PYTHON" phase5_segment/scripts/segment_alignment.py \
  --ckpt "$CKPT" \
  --config "$CONFIG" \
  --mode val \
  --num_samples 10 \
  --decode_policy preserve_null \
  --word_confidence_threshold 0.0 \
  --word_null_margin 0.0 \
  --min_word_segment_frames 3 \
  --output_dir "$ROOT/phase5_segment/outputs/phase1_metadata_val_smoke"
```

Confirm that the output contains ten records, feature/frame counts look
plausible, `decode_policy` is `preserve_null`, and no clips were skipped before
submitting all splits. Review `decoded_null_ratio`, `unaligned_tokens`, repeated
single-token runs, and any `num_source_frames > num_inferred_frames` records.

Use `--decode_policy fill_all` plus the four legacy boundary flags only when a
downstream workflow explicitly requires every inferred frame to have a word.

### 8.3 Full split

Use the same command inside a persistent `sbatch` job, changing:

```text
--mode train|val|test
--num_samples 0
--output_dir <a different directory for each split>
```

Use one output directory per checkpoint and split. Do not merge output from
different checkpoints into the same `segmentation_log.json`.

The script incrementally replaces `segmentation_log.json` every 500 processed
samples and writes it once more at completion. Missing features, zero-frame
clips, and alignment exceptions are printed and skipped; they do not produce
error records. Therefore, compare the final JSON record count with the expected
annotation count instead of assuming every requested sample succeeded.

## 9. Output and rendering contract

### 9.1 Segmentation logs

Phase 5 writes:

```text
<output_dir>/segmentation_log.json
<output_dir>/segmentation_log.txt
```

One abridged JSON record has this structure:

```json
{
  "index": 0,
  "fileid": "--7E2sU6zP4_10-5-rgb_front",
  "text": "BASICALLY ELEMENT PAGE CALL MEAN ENRICH COLOR DECORATIVE BECAUSE.",
  "content_tokens": ["basically", "element", "page", "call", "mean", "enrich", "color", "decorative", "because."],
  "decode_policy": "preserve_null",
  "decoder_params": {
    "word_confidence_threshold": 0.0,
    "word_null_margin": 0.0,
    "min_word_segment_frames": 3
  },
  "num_source_frames": 365,
  "num_orig_frames": 365,
  "num_inferred_frames": 365,
  "num_downsampled": 91,
  "null_ratio": 0.2198,
  "model_null_ratio": 0.2198,
  "decoded_null_ratio": 0.6795,
  "unaligned_tokens": ["page", "call", "mean", "color"],
  "segments": [
    {
      "token": "[NULL]",
      "token_col": 0,
      "ds_start": -1,
      "ds_end": -1,
      "orig_start": 0,
      "orig_end": 3,
      "score": 0.4201,
      "is_null": true
    },
    {
      "token": "basically",
      "token_col": 1,
      "ds_start": -1,
      "ds_end": -1,
      "orig_start": 3,
      "orig_end": 7,
      "score": 0.2813,
      "is_null": false
    }
  ]
}
```

Interpretation:

- `index` is the index in the split annotation array;
- `text` is the supplied alignment label, not model recognition output;
- `decode_policy` and `decoder_params` make the emitted geometry reproducible;
- `num_source_frames` is the full feature length, while `num_inferred_frames`
  and legacy `num_orig_frames` describe the processed prefix;
- `num_downsampled` is the temporal encoder length;
- `null_ratio` is a compatibility alias for `model_null_ratio`, the model's soft
  NULL assignment before decoding;
- `decoded_null_ratio` is the fraction of inferred frames emitted as explicit
  NULL; it is normally zero for `fill_all`;
- `unaligned_tokens` lists supplied content-token columns with no emitted word
  segment;
- under `preserve_null`, `score` is the mean assigned-column probability over
  the frame run; under `fill_all`, it is alignment mass for the selected
  downsampled interval. It is not calibrated across clips;
- `is_null` should be used instead of inferring NULL only from display text;
- frame intervals use the half-open `[start, end)` convention.

The loader appends a period to non-empty labels. In the current single-model
word reconstruction, punctuation attached to the last word can remain part of
the displayed token, for example `because.`. Standalone punctuation is
filtered, but consumers should normalize attached punctuation if they require
canonical vocabulary keys.

### 9.2 Rendered videos

`phase5_segment/scripts/render_segmentation_video.py` appends a synchronized
timeline panel beneath the original How2Sign frames:

```bash
"$PYTHON" phase5_segment/scripts/render_segmentation_video.py \
  --segmentation_json "$ROOT/phase5_segment/outputs/phase1_metadata_val_smoke/segmentation_log.json" \
  --video_root /media/cvpr/haomian/data/how2sign/sentence_level \
  --split val \
  --output_dir "$ROOT/phase5_segment/outputs/phase1_metadata_val_smoke/rendered"
```

The renderer displays word runs with stable per-token colors, explicit NULL in
gray, decoded NULL percentage, the current word or `[NULL]`, unaligned tokens,
and a frame-synchronized playhead. Frames after `num_inferred_frames` are shown
as `UNINFERRED`. It preserves the source audio when available and reads the FPS
for each source MP4. Use `--strict_frame_count` to turn a frame-count mismatch
warning into an error, and `--overwrite` to replace an existing render.

## 10. Quality control and downstream use

Before extracting word clips or using segments as pseudo-ground truth:

1. verify output record count against the annotation count;
2. inspect missing/skip messages in the job log;
3. compare `model_null_ratio` with `decoded_null_ratio`;
4. inspect `unaligned_tokens`, low scores, unusually long runs, and samples
   dominated by one repeated word;
5. for `fill_all`, sort segments by `orig_start` for timeline display;
6. generate alignment heatmaps with
   `phase5_segment/scripts/visualize_alignment.py`;
7. render source videos with
   `phase5_segment/scripts/render_segmentation_video.py`;
8. manually confirm that words and frame boundaries agree.

NULL ratios are review signals, not calibrated acceptance thresholds. A high
`decoded_null_ratio` can indicate weak word evidence, while a low value is not
automatically good: a decoder that repeatedly chooses one word can produce low
NULL coverage and still be unusable. Segmented clips should be considered
supplementary pseudo-labeled data, not equivalent to manually annotated
word-level recordings.

For downstream frame extraction, slice only non-NULL word segments:

```python
if not segment["is_null"]:
    word_frames = video_frames[orig_start:orig_end]
```

Never extract `[NULL]` as a word clip. Do not treat the source tail beginning at
`num_inferred_frames` as NULL or as a neighboring word; it is UNINFERRED.

Preserve the source `fileid`, checkpoint identity, config, split, decoder
policy and parameters, frame range, and alignment score in derived-dataset
metadata so a word clip remains traceable to this segmentation run.

## 11. Reproducibility checklist

Before a production segmentation run, record or verify:

- metadata manifest MD5 values from `conversion_summary.json`;
- exact annotation directory and split size;
- feature root, suffix, format, pooling, and missing-frame policy;
- checkpoint filename and checksum;
- saved merged project config from the same run;
- Phase-4/Phase-5 model-code compatibility;
- `max_frame_len` and number of clips exceeding it;
- decoding policy and the matching decoder parameters;
- both NULL ratios, unaligned-token counts, and repeated-token-run checks;
- Slurm job ID, output directory, and job log;
- final output count and list of skipped samples;
- manual quality-control sample results.

No part of the local run procedure requires modifying the source project on
`nyuair127`; it should remain a read-only migration reference.
