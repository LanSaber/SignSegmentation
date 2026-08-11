# Local Sign Segmentation

This workspace is a read-only migration of the SpaMo phase 1 text-to-gloss,
phase 4 training and phase 5 segmentation projects from `nyuair127`, adapted
to consume the local How2Sign bbox ROI feature archives.

## Layout

- `phase1_pseudo_gloss/`: English -> ASL pseudo-gloss text front-end (SpaCy POS
  filtering + 27K-vocab phrase merge + ASL grammar reorder). Produces the gloss
  token sequences that phase 5 aligns to video frames. CPU-only; deps already
  present in the `signsegmentation` env (spacy, pandas, tqdm, `en_core_web_sm`).
- `phase4_seg_train/`: migrated training source
- `phase5_segment/`: migrated segmentation source
- `assets/annotations/how2sign_aslgloss_full/`: train/val/test annotations
- `assets/checkpoints/how2sign_contrastive_single/`: migrated checkpoint
- `assets/hf_cache/`: offline `google/flan-t5-xl` cache
- `run_local_train.sh`: local ROI training entry point
- `run_local_segment.sh`: local ROI segmentation entry point

The validated Python path is:

```bash
/media/cvpr/haomian/python_envs/signsegmentation/bin/python
```

`signsegmentation` is a stable alias to the pre-existing compatible
`/media/cvpr/haomian/python_envs/spamo` environment. The SMB filesystem does
not support the permission operations needed to build a separate `venv`.
Do not run `pip install` through this alias if the shared base environment
must remain unchanged.

## Segmentation

One test sample (safe default):

```bash
cd /media/cvpr/haomian/SignSegmentation
./run_local_segment.sh
```

Selected annotation indices:

```bash
SAMPLE_INDICES=0,10,20 ./run_local_segment.sh test
```

Full split (`0` means all samples):

```bash
./run_local_segment.sh test 0
./run_local_segment.sh val 0
./run_local_segment.sh train 0
```

The first process invocation takes roughly two to four minutes to load the
model shards and checkpoint from shared storage.

## Training

```bash
cd /media/cvpr/haomian/SignSegmentation
./run_local_train.sh local_roi_single 42
```

The local training config is
`phase4_seg_train/configs/local_roi_train.yaml`. It uses the ASL-gloss
annotations copied during migration and the ROI features under:

```text
/media/cvpr/zhewen/dataset/how2sign/bbox/orig_bboxes_c003_p12_loose/roi
```

## ROI adaptation

Each source `.npz` stores a variable number of face/hand rows:

- `features`: `[N_regions, 2048]`
- `frame_index`: one-based original-frame index for each row
- `box_geom`: `[T_frames, 17]`

`dataset/roi_features.py` mean-pools the available ROI rows per original
frame and fills a completely missing frame from its nearest valid neighbor.
The result is `[T_frames, 2048]`, preserving the frame coordinate system used
by phase 5.

The migrated checkpoint was trained on full-frame CLIP CLS features, not
ROI-pooled patch features. The successful smoke test proves structural and
runtime compatibility only. ROI segmentation quality should be evaluated
after training or fine-tuning the visual path with the phase 4 local config.

## Coverage

The local ROI set matches:

- train: 31,047 of 31,165 annotation IDs (118 absent)
- validation: 1,739 of 1,741 (2 absent)
- test: 2,343 of 2,357 (14 absent)

Missing features are skipped by the existing pipeline. No remote files were
modified during migration. Source and large assets were checksum-verified
against `nyuair127` immediately after copying.
