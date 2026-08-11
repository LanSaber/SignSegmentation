# PHOENIX CTC gloss-segmentation baseline

This folder is a self-contained baseline for the same label-conditioned temporal
segmentation problem as Phase 4/5, using standard Connectionist Temporal
Classification (CTC) instead of Flan-T5 plus Sinkhorn optimal transport.

The baseline consumes the existing standardized PHOENIX features:

```text
assets/features/phoenix_smplx_rot6d/{train,val,test}/
  <sequence>_smplx_rot6d.npy       [T, 256], float32, 20 FPS
```

Gloss labels and frame counts come from the safe source JSONL manifests under:

```text
/media/cvpr/haomian/data/SOKE_FLOW/phoenix_upper_smplx/meta/
  manifest_{train,val,test}.jsonl
```

The JSONL source avoids deserializing the pickled Phase-4 annotation arrays. The
features and source motion have a one-to-one frame mapping.

## What the baseline does

```text
[B,T,256] standardized rot6d
  -> Linear + three residual temporal Conv1d blocks (stride 1)
  -> two-layer bidirectional LSTM
  -> frame logits over 1085 train glosses + CTC blank
  -> CTCLoss against the sentence gloss sequence
```

There is no temporal downsampling. This preserves frame-accurate boundaries and
keeps all PHOENIX sequences CTC-feasible. Validation reports greedy gloss WER as
a recognizer sanity metric; segmentation uses the known gloss sequence and CTC
Viterbi forced alignment.

The forced aligner extracts each token's CTC peak and partitions the timeline at
midpoints between successive peaks. Minimum-duration constraints are imposed on
the complete boundary sequence. If a sentence contains an OOV gloss, has no
valid CTC path, or cannot satisfy the requested minimum duration, the **entire
sentence** uses a non-overlapping even-split fallback. It never mixes CTC and
fallback spans within one record.

## Train locally

From the repository root:

```bash
bash ctc_baseline/run_train.sh phoenix_smplx_rot6d
```

Equivalent explicit command:

```bash
/media/cvpr/haomian/python_envs/signsegmentation/bin/python \
  -m ctc_baseline.train \
  --output-dir ctc_baseline/runs/phoenix_smplx_rot6d \
  --batch-size 64 \
  --epochs 150 \
  --precision bf16 \
  --device cuda
```

The output directory contains:

```text
gloss_vocab.json
run_config.json
metrics.jsonl
checkpoints/best.pt       lowest validation WER
checkpoints/last.pt       latest completed epoch
```

An existing `last.pt` is never overwritten accidentally. Resume explicitly:

```bash
python -m ctc_baseline.train \
  --output-dir ctc_baseline/runs/phoenix_smplx_rot6d \
  --resume ctc_baseline/runs/phoenix_smplx_rot6d/checkpoints/last.pt
```

## Train on Slurm

The launcher follows the project's stable two-node, one-GPU-per-node layout:

```bash
sbatch ctc_baseline/slurm_train_phoenix.sbatch
```

It uses Slurm rank variables directly and writes a distinct run directory keyed
by the job ID. Override `RUN_NAME` when submitting if desired.

## Forced alignment

Align validation with the best checkpoint:

```bash
bash ctc_baseline/run_align.sh \
  ctc_baseline/runs/phoenix_smplx_rot6d/checkpoints/best.pt \
  val
```

Align every split explicitly:

```bash
python -m ctc_baseline.align \
  --checkpoint ctc_baseline/runs/phoenix_smplx_rot6d/checkpoints/best.pt \
  --splits train val test \
  --min-segment-frames 4 \
  --device cuda
```

Each split gets:

```text
alignments/<split>/ctc_alignments.jsonl
alignments/<split>/segmentation_log.json
```

`segmentation_log.json` follows the useful Phase-5 record fields: `fileid`,
`text`, frame counts, half-open `[orig_start, orig_end)` segments, scores, and
fallback metadata. It can be consumed by the existing visualization tooling.

## Interpretation

CTC blank is structural and is not the same as Phase 5's learned semantic NULL.
The midpoint decoder absorbs blank intervals into neighboring gloss segments,
so `decoded_null_ratio` is zero. `model_null_ratio` in the compatibility output
is the mean blank posterior and should not be compared directly with Sinkhorn's
NULL ratio.

This fixed-vocabulary baseline is intended for the exact PHOENIX gloss target.
It should not be treated as a drop-in objective for spoken German text or noisy,
reordered How2Sign pseudo-gloss.

## Tests and CPU smoke run

```bash
python -m unittest discover -s ctc_baseline/tests -v

python -m ctc_baseline.train \
  --output-dir /tmp/signseg_ctc_smoke \
  --limit-train 8 --limit-val 4 \
  --model-dim 16 --conv-layers 1 \
  --lstm-hidden 8 --lstm-layers 1 \
  --batch-size 2 --num-workers 0 \
  --epochs 1 --warmup-epochs 0 \
  --precision fp32 --device cpu
```
