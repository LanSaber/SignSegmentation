# Four-sentence How2Sign CTC memorization check

This launcher exercises the pose-to-gloss CTC path on:

```text
/media/cvpr/haomian/data/toy_datasets/how2sign_4sentences_soke_upper_smplx_GUAVA
```

The dataset contains four test sequences, 788 motion frames, and 35 target
tokens (34 unique labels). Each frame is a normalized 133-D compact SMPL-X
vector at 24 FPS.

## Run

```bash
sbatch ctc_baseline/slurm_train_toy_how2sign_guava_memorize_offline.sbatch
```

The launcher intentionally trains and validates on the same four `test`
examples. It disables dropout and weight decay and runs a long cosine schedule.
This is an overfit/memorization test of the implementation, not a validation
protocol or a measure of generalization.

Outputs are written under:

```text
ctc_baseline/runs/how2sign_4sentences_guava_ctc_memorize_<job-id>/
  gloss_vocab.json
  train_config.json
  checkpoints/best.pt
  checkpoints/last.pt
  alignments/test.jsonl
```

The forced aligner uses `--min_segment_frames 1`. CTC emissions are normally
peaky, so rejecting token cores shorter than four frames triggers fallback for
otherwise valid paths. Midpoint expansion still partitions the full sequence
into contiguous, non-overlapping gloss spans.

## Interpretation

Zero greedy WER on these four training examples confirms that the recognizer,
CTC objective, vocabulary, batching, checkpoint, and forced-alignment path can
fit and decode the toy data. It does **not** establish meaningful temporal
localization. A bidirectional model can identify the sentence and emit its
memorized labels near the sequence edges; inspect the resulting boundaries
before treating them as supervision.

For an actual segmentation experiment, use disjoint train/validation samples,
repeated gloss instances across different contexts, and a boundary metric
against timestamped annotations.
