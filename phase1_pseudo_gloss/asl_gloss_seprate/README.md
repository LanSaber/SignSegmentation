# ASL Gloss Extraction

Vocabulary-based English → ASL gloss segmentation. Matches words against a 25K-entry sign language video corpus (`gloss.csv`), ensuring every extracted gloss has a corresponding video.

## How It Works

1. Expand contractions (`didn't` → `did not`)
2. Tokenize with phrase awareness (`good morning`, `how are you` → single tokens)
3. Filter stop words
4. Multi-level vocabulary lookup:
   - **Exact match** (confidence 0.95) — word found directly in corpus
   - **Lemma match** (confidence 0.90) — `sitting` → `sit`
   - **Double-lemma match** (confidence 0.85) — both input and vocab lemmatized

## Quick Start

```bash
pip install spacy
python -m spacy download en_core_web_sm

# Single sentence
python asl_gloss_extract.py "Good morning, how are you today?"

# From file
python asl_gloss_extract.py --input sentences.txt --output results.json

# From TSV (How2Sign / OpenASL format)
python asl_gloss_extract.py --tsv data.tsv --column sentence --output results.json
```

## Example

```
Input:  "Good morning, how are you today?"
Output: ["GOOD MORNING", "HOW ARE YOU", "TODAY"]
```

Compared to the original spaCy POS-filter approach (`pseudo_gloss_en.py`):
- Original: `["GOOD", "MORNING", "YOU", "TODAY"]` (4 separate words)
- This tool: `["GOOD MORNING", "HOW ARE YOU", "TODAY"]` (phrase-aware, corpus-matched)

## Files

```
asl_gloss_seprate/
├── asl_gloss_extract.py   # Main script
├── data/
│   └── gloss.csv          # ASL vocabulary, 27,080 rows (committed to git)
└── README.md
```

### `gloss.csv` — 27K ASL vocabulary

`data/gloss.csv` is **committed to this repo** (3.4 MB, 27,080 rows,
md5 `4ec2061601bcfbb98e92f8d41a114be2`). It is the canonical production
vocabulary from the chatsign-auto pipeline
(`/mnt/data/chatsign-auto-videos/ASL-final-27K-202603/gloss.csv` on the
chatsign server). No fetch step is required — `asl_gloss_extract.py`
uses the file directly out of the clone.

**What this script uses from `gloss.csv`**: only the `word` column (for
vocabulary / phrase lookup). The `ref` column is passed through to the
output JSON as metadata and is **not** resolved to a video file here.

### Where the matching 27K videos live (if you need them)

`gloss.csv`'s `ref` column lists a filename for every row (e.g.
`i7joqh2iwi_hiya_complete.mp4`). Those 27,090 rendered hiya-avatar mp4s
are NOT in this repo — they total ~21 GB. The production pipeline keeps
them on the chatsign server:

- **Server**: `chatsign@ssh.chatsign.ai`
- **Video directory**: `/mnt/data/chatsign-auto-videos/ASL-final-27K-202603/videos/`
- **Naming**: `<10-char-id>_hiya_complete.mp4` (and a few `.h264.mp4` variants)
- **File count**: 27,090 mp4, ~21 GB total

The companion sentence-level corpora live next to it under the same root:

- `/mnt/data/chatsign-auto-videos/opensl_data/` — OpenASL sentence videos (50,007 mp4, ~11 GB)
- `/mnt/data/chatsign-auto-videos/how2sign_data/` — How2Sign sentence videos (31,047 mp4, ~31 GB)

The chatsign-auto backend resolves each gloss to a video via
`backend/core/dataset_videos.py::_find_gloss_videos` (reads `gloss.csv`
once, maps `word.lower() → [ref, ...]`, then opens `videos/{ref}`). If
you want to replicate that flow locally, mount/rsync the
`ASL-final-27K-202603/` directory and point your code at it — but this
repo's `asl_gloss_extract.py` itself does NOT need those video files.

## gloss.csv Format

| Column | Description |
|--------|-------------|
| ref | Video filename (e.g. `pwi0ppcomk_hiya.mp4`) |
| word | Sign vocabulary entry |
| sourceid | Source corpus ID |
| synset_id | WordNet synset ID |
| gloss | English definition |
| alternate_words | Synonyms |

## Dependencies

- Python >= 3.8
- spaCy + `en_core_web_sm`
- pandas (optional, for TSV input)
