# Pseudo Gloss English

Convert English sentences into pseudo glosses for sign language research. Provides three approaches:

1. **POS-based filtering** (`pseudo_gloss_en.py`) — extracts content words via SpaCy POS tagging
2. **ASL vocabulary matching** (`asl_gloss_seprate/`) — matches against a 25K-entry ASL video corpus
3. **Combined pipeline** (`combined_pipeline.py`) — ASL phrase merging + POS filtering (recommended)

## Combined Pipeline (Recommended)

The combined pipeline (`combined_pipeline.py`) chains both approaches:

1. **Contraction expansion** (`didn't` → `did not`)
2. **ASL vocabulary phrase merging** — multi-word signs like `how are you`, `good morning` become single tokens (`HOW_ARE_YOU`, `GOOD_MORNING`)
3. **Contextual POS filtering** — remaining single words are POS-tagged in sentence context, keeping only content words (`NOUN`, `VERB`, `ADJ`, `ADV`, `NUM`, `PRON`, `PROPN`)

**Example:**

```
Original:     "And I'm a psychologist in Manhattan, New York City, where I have my own private practice."
Pseudo Gloss: NEW_YORK I_AM PSYCHOLOGIST MANHATTAN CITY I HAVE MY OWN PRIVATE PRACTICE
              (16 words → 11 tokens, multi-word "New York" merged, function words removed)
```

**Usage:**

```python
from combined_pipeline import process_sentences

results = process_sentences(["Good morning, how are you today?"])
# {"Good morning, how are you today?": ["GOOD_MORNING", "HOW_ARE_YOU", "TODAY"]}
```

**CLI (runs 20 How2Sign examples by default):**

```bash
python combined_pipeline.py
```

## Environment Setup

### Requirements

- Python >= 3.8
- SpaCy
- pandas
- tqdm

### Installation

```bash
pip install spacy pandas tqdm
python -m spacy download en_core_web_sm
```

## Scripts

### 1. `combined_pipeline.py` — Combined Pipeline (Recommended)

Chains ASL vocabulary phrase merging with POS-based filtering. See above for details.

### 2. `pseudo_gloss_en.py` — POS-only (How2Sign)

Processes the How2Sign dataset TSV file. Reads the `sentence` column.

**Before running**, modify the paths at the top of the script:

```python
tsv_path = "data/how2sign/data.tsv"
output_path = "data/how2sign/processed_words.pkl"
```

```bash
python pseudo_gloss_en.py
```

### 3. `pseudo_gloss_en_openasl.py` — POS-only (OpenASL)

Processes the OpenASL dataset TSV file. Reads the `raw-text` column.

```bash
python pseudo_gloss_en_openasl.py
```

### 4. `asl_gloss_seprate/asl_gloss_extract.py` — ASL Vocabulary Matching

Vocabulary-based extraction with phrase awareness. See `asl_gloss_seprate/README.md`.

```bash
python asl_gloss_seprate/asl_gloss_extract.py "Good morning, how are you today?"
```

> `asl_gloss_seprate/data/gloss.csv` (3.4 MB, 27,080 rows, md5 `4ec2061601bcfbb98e92f8d41a114be2`)
> is **committed to this repo** — no fetch step is needed. It mirrors the chatsign-auto
> production vocabulary at `/mnt/data/chatsign-auto-videos/ASL-final-27K-202603/gloss.csv`.
>
> The matching **27,090 hiya-avatar mp4 files** are NOT in this repo (~21 GB). If you
> need the actual videos (this script itself doesn't — only the `word` column is read),
> they live at `chatsign@ssh.chatsign.ai:/mnt/data/chatsign-auto-videos/ASL-final-27K-202603/videos/`.
> Details in `asl_gloss_seprate/README.md`.

### 5. `asl_gloss_seprate/import_asl_videos.py` — Pull ASL Dictionary Clips into `word_lib/`

For the **concat-augmentation** flow (Phase 2.5 in the top-level README):
imports per-utterance ASL signing clips from a Uni-Sign / SLRT pool into
the canonical `data_raw/word_lib/<WORD>/asl_<utterance_id>.mp4` layout.
These clips become the C category in `preprocess/06b_build_concat_aug.py`.

```bash
python asl_gloss_seprate/import_asl_videos.py \
    --word-lib    data_raw/word_lib \
    --vocab-jsonl ~/junyi/unisign/Uni-Sign/data/ASL/train.jsonl \
    --video-pool  ~/junyi/SLRT/data/aslData/videos \
    --max-per-gloss 10
```

Defaults assume **nyuair@10.224.36.127** layout:
- `--vocab-jsonl ~/junyi/unisign/Uni-Sign/data/ASL/train.jsonl` (46 951 utterances → 27 528 unique phrases)
- `--video-pool  ~/junyi/SLRT/data/aslData/videos` (48 846 mp4s)

Each line of `train.jsonl` has `{utterance_id, video_path, tokens}`. The
script normalizes each existing `word_lib/<WORD>` dir (UPPER-WITH-DASHES)
to `"lower with spaces"`, looks up matches in the phrase index, and copies
(or symlinks with `--link`) the mp4s. A per-WORD audit trail is written
to `data_raw/word_lib_asl_manifest.json`.

This is the script test_real used (ad-hoc on 2026-04-27) to import 1 294
ASL clips spanning 452 word_lib directories. **Do not confuse the SLRT
ASL pool with the hiya-avatar 27K corpus** — they are separate sources;
this script targets the SLRT pool only.

## Input Format

- **How2Sign**: TSV with `sentence` column (or `SENTENCE` in the raw CSV)
- **OpenASL**: TSV with `raw-text` column

## Output Format

### POS scripts (`pseudo_gloss_en*.py`)

Pickle file (`.pkl`) with:

| Key | Type | Description |
|-----|------|-------------|
| `dict_sentence` | `dict[str, list[str]]` | Original sentence → pseudo gloss word list |
| `dict_lem_to_id` | `dict[str, int]` | Word → integer ID |
| `dict_lem_counter` | `dict[str, int]` | Word frequency counts |

### Combined pipeline (`combined_pipeline.py`)

Returns a `dict[str, list[str]]` mapping sentences to gloss token lists.

### ASL extraction (`asl_gloss_extract.py`)

JSON with `glosses`, `descriptions`, `vocab`, `match_details`, `unmatched`.

## Model

- **SpaCy model**: `en_core_web_sm` (English, ~15 MB)
- No GPU required
