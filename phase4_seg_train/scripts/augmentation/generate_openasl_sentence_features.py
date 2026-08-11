"""
Generate sentence-level features for OpenASL pseudo gloss sentences.
Optimized with multiprocessing for speed.
"""

import os
import json
import csv
import numpy as np
from pathlib import Path
from collections import defaultdict
from nltk.stem import WordNetLemmatizer
from tqdm import tqdm
from multiprocessing import Pool, cpu_count


def lemmatize_word(lemmatizer, word):
    word_lower = word.lower()
    lemmas = set()
    for pos in ['v', 'n', 'a', 'r']:
        lemmas.add(lemmatizer.lemmatize(word_lower, pos))
    return min(lemmas, key=len)


FEAT_DIR = "/home/nyuair/118-data-003/spamo/asl/features/clip-vit-large-patch14_asl"
OUT_FEAT_DIR = "/home/nyuair/junyi/code/SpaMo_openasl/assets/openasl/sentence_features_ordered"


def process_one_sentence(args):
    """Process a single sentence: load features, concat, downsample, save."""
    idx, token_uid_list = args
    # token_uid_list: [(token, vocab_token, uid), ...]

    features = []
    mapping = []
    for token, vocab_token, uid in token_uid_list:
        if uid == "NO_MATCH":
            mapping.append((idx, token, "NO_MATCH", "NO_MATCH"))
            continue
        feat_path = os.path.join(FEAT_DIR, f"{uid}_s2wrapping.npy")
        if os.path.exists(feat_path):
            feat = np.load(feat_path)
            features.append(feat)
            mapping.append((idx, token, vocab_token, uid))
        else:
            mapping.append((idx, token, vocab_token, f"NO_FEAT_{uid}"))

    if features:
        concatenated = np.concatenate(features, axis=0)
        downsampled = concatenated[::10]
        out_path = os.path.join(OUT_FEAT_DIR, f"{idx}.npy")
        np.save(out_path, downsampled)
        return mapping, True, len(features)
    else:
        return mapping, False, 0


def main():
    base_dir = Path("/home/nyuair/junyi/code/SpaMo_openasl")
    train_jsonl = "/home/nyuair/junyi/unisign/Uni-Sign/data/ASL/train.jsonl"
    sentences_tsv = base_dir / "assets/openasl/extra_sentences_15000.tsv"
    out_mapping = base_dir / "assets/openasl/sentence_gloss_mapping.tsv"

    os.makedirs(OUT_FEAT_DIR, exist_ok=True)

    lemmatizer = WordNetLemmatizer()

    # 1. Build lemma -> videos mapping
    print("Building lemma -> video mapping from train.jsonl...")
    lemma_to_videos = defaultdict(list)
    with open(train_jsonl) as f:
        for line in f:
            obj = json.loads(line)
            uid = obj["utterance_id"]
            for t in obj["tokens"]:
                lemma = lemmatize_word(lemmatizer, t)
                lemma_to_videos[lemma].append((t, uid))
    print(f"  Unique lemmas: {len(lemma_to_videos)}")

    # 2. Load sentences
    print("Loading sentences...")
    sentences = []
    with open(sentences_tsv) as f:
        reader = csv.DictReader(f, delimiter='\t')
        for row in reader:
            sentences.append(row)
    print(f"  Sentences: {len(sentences)}")

    # 3. Pre-compute all token->uid assignments (single-threaded, fast)
    print("Pre-computing token assignments...")
    lemma_counter = defaultdict(int)
    all_tasks = []  # list of (idx, [(token, vocab_token, uid), ...])

    total_tokens = 0
    total_matched = 0

    for idx, row in enumerate(sentences):
        pseudo_gloss = row["pseudo_gloss"]
        tokens = pseudo_gloss.split()
        token_uid_list = []

        for token in tokens:
            total_tokens += 1
            lemma = lemmatize_word(lemmatizer, token)

            if lemma not in lemma_to_videos:
                token_uid_list.append((token, "NO_MATCH", "NO_MATCH"))
                continue

            total_matched += 1
            videos = lemma_to_videos[lemma]
            counter = lemma_counter[lemma]
            vocab_token, uid = videos[counter % len(videos)]
            lemma_counter[lemma] = counter + 1
            token_uid_list.append((token, vocab_token, uid))

        all_tasks.append((idx, token_uid_list))

    print(f"  Total tokens: {total_tokens}, matched: {total_matched} ({total_matched/total_tokens:.1%})")

    # 4. Process in parallel
    n_workers = min(32, cpu_count())
    print(f"Processing {len(all_tasks)} sentences with {n_workers} workers...")

    all_mapping = []
    processed = 0
    skipped = 0

    with Pool(n_workers) as pool:
        for mapping, success, n_feat in tqdm(
            pool.imap(process_one_sentence, all_tasks, chunksize=64),
            total=len(all_tasks)
        ):
            all_mapping.extend(mapping)
            if success:
                processed += 1
            else:
                skipped += 1

    # 5. Save mapping table
    print("Saving mapping table...")
    with open(out_mapping, "w") as f:
        f.write("sentence_idx\tpseudo_gloss_token\tvocab_token\tutterance_id\n")
        for sent_idx, token, vocab_token, uid in all_mapping:
            f.write(f"{sent_idx}\t{token}\t{vocab_token}\t{uid}\n")

    # 6. Report
    print(f"\n=== Summary ===")
    print(f"Total sentences: {len(sentences)}")
    print(f"Processed: {processed}")
    print(f"Skipped: {skipped}")
    print(f"Total tokens: {total_tokens}")
    print(f"Tokens matched: {total_matched} ({total_matched/total_tokens:.1%})")

    print(f"\nSample output shapes:")
    for i in [0, 1, 2, 100, 1000]:
        p = os.path.join(OUT_FEAT_DIR, f"{i}.npy")
        if os.path.exists(p):
            feat = np.load(p)
            print(f"  {i}.npy: {feat.shape}")


if __name__ == "__main__":
    main()
