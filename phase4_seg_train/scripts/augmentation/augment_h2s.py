"""
Augment How2Sign dataset:
1. Copy all feature .npy files with _01 suffix (before postfix)
   e.g. xxxxx_s2wrapping.npy -> xxxxx_01_s2wrapping.npy
2. Create new preprocess info where the pseudo gloss (text) is randomly shuffled
3. Merge original + augmented into a new preprocess directory
"""

import os
import shutil
import random
import numpy as np
from pathlib import Path
from tqdm import tqdm
from collections import OrderedDict

random.seed(42)

FEAT_ROOT = Path("/home/nyuair/118-data-003/spamo/how2sign/clip-vit-large-patch14_feat_How2Sign")
ANNO_ROOT = Path("/home/nyuair/junyi/code/SpaMo_h2s/preprocess/how2sign")
OUTPUT_ANNO_ROOT = Path("/home/nyuair/junyi/code/SpaMo_h2s/preprocess/how2sign_aug2x")
POSTFIX = "_s2wrapping"


def shuffle_pseudo_gloss(text: str) -> str:
    """Randomly shuffle words in pseudo gloss text."""
    words = text.strip().split()
    random.shuffle(words)
    return ' '.join(words)


def augment_split(split: str):
    """Augment a single split (train/val/test)."""
    feat_dir = FEAT_ROOT / split
    if not feat_dir.exists():
        print(f"  Feature dir {feat_dir} does not exist, skipping.")
        return

    # Load annotation
    anno_path = ANNO_ROOT / f"{split}_info.npy"
    if not anno_path.exists():
        print(f"  Anno file {anno_path} does not exist, skipping.")
        return

    raw = np.load(anno_path, allow_pickle=True)
    if raw.shape == ():
        data = raw.item()  # dict format
        is_dict = True
        prefix = data.get('prefix', split)
        entries = OrderedDict()
        for k in sorted(k for k in data.keys() if k != 'prefix'):
            entries[k] = data[k]
    else:
        is_dict = False
        entries = list(raw)
        prefix = split

    num_original = len(entries)
    print(f"  {split}: {num_original} original entries")

    # List feature files
    feat_files = list(feat_dir.glob(f"*{POSTFIX}.npy"))
    print(f"  {split}: {len(feat_files)} feature files")

    # Build fileid -> feature file mapping
    fileid_to_feat = {}
    for f in feat_files:
        # filename: xxxxx_s2wrapping.npy -> fileid = xxxxx
        fname = f.name
        fileid = fname.replace(f"{POSTFIX}.npy", "")
        fileid_to_feat[fileid] = f

    # Step 1: Copy features with _01 suffix
    print(f"  Copying features with _01 suffix...")
    copied = 0
    for fileid, src_path in tqdm(fileid_to_feat.items(), desc=f"  Copy {split}"):
        dst_name = f"{fileid}_01{POSTFIX}.npy"
        dst_path = feat_dir / dst_name
        if not dst_path.exists():
            shutil.copy2(src_path, dst_path)
        copied += 1

    print(f"  Copied {copied} feature files")

    # Step 2: Create augmented annotation entries
    if is_dict:
        new_data = OrderedDict()
        new_data['prefix'] = prefix

        # Original entries
        idx = 0
        for k in entries:
            new_data[idx] = entries[k]
            idx += 1

        # Augmented entries (shuffled pseudo gloss)
        augmented_count = 0
        for k in entries:
            entry = entries[k]
            fileid = entry.get('fileid') or entry.get('id')

            # Check if this fileid has a feature file
            if fileid not in fileid_to_feat:
                continue

            new_entry = dict(entry)
            new_entry['fileid'] = f"{fileid}_01"
            new_entry['folder'] = f"{fileid}_01"

            # Shuffle the pseudo gloss (text field)
            new_entry['text'] = shuffle_pseudo_gloss(entry.get('text', ''))

            # Keep original_text unchanged
            # Mark as augmented
            new_entry['augmented'] = True

            new_data[idx] = new_entry
            idx += 1
            augmented_count += 1

        print(f"  Created {augmented_count} augmented entries (total: {idx})")

    else:
        # Array format
        new_entries = list(entries)  # original

        augmented_count = 0
        for entry in entries:
            fileid = entry.get('fileid') or entry.get('id')

            if fileid not in fileid_to_feat:
                continue

            new_entry = dict(entry)
            new_entry['fileid'] = f"{fileid}_01"
            new_entry['folder'] = f"{fileid}_01"
            new_entry['text'] = shuffle_pseudo_gloss(entry.get('text', ''))
            new_entry['augmented'] = True

            new_entries.append(new_entry)
            augmented_count += 1

        print(f"  Created {augmented_count} augmented entries (total: {len(new_entries)})")
        new_data = np.array(new_entries, dtype=object)

    # Step 3: Save augmented annotation
    out_path = OUTPUT_ANNO_ROOT / f"{split}_info.npy"
    np.save(out_path, new_data)
    print(f"  Saved to {out_path}")

    # Also copy _ml version if exists
    ml_path = ANNO_ROOT / f"{split}_info_ml.npy"
    if ml_path.exists():
        # Same augmentation for ml version
        raw_ml = np.load(ml_path, allow_pickle=True)
        if raw_ml.shape == ():
            data_ml = raw_ml.item()
            is_dict_ml = True
        else:
            is_dict_ml = False

        if is_dict_ml:
            new_data_ml = OrderedDict()
            new_data_ml['prefix'] = data_ml.get('prefix', prefix)
            idx = 0
            for k in sorted(k for k in data_ml.keys() if k != 'prefix'):
                new_data_ml[idx] = data_ml[k]
                idx += 1
            for k in sorted(k for k in data_ml.keys() if k != 'prefix'):
                entry = data_ml[k]
                fileid = entry.get('fileid') or entry.get('id')
                if fileid not in fileid_to_feat:
                    continue
                new_entry = dict(entry)
                new_entry['fileid'] = f"{fileid}_01"
                new_entry['folder'] = f"{fileid}_01"
                new_entry['text'] = shuffle_pseudo_gloss(entry.get('text', ''))
                new_entry['augmented'] = True
                new_data_ml[idx] = new_entry
                idx += 1
        else:
            new_entries_ml = list(raw_ml)
            for entry in list(raw_ml):
                fileid = entry.get('fileid') or entry.get('id')
                if fileid not in fileid_to_feat:
                    continue
                new_entry = dict(entry)
                new_entry['fileid'] = f"{fileid}_01"
                new_entry['folder'] = f"{fileid}_01"
                new_entry['text'] = shuffle_pseudo_gloss(entry.get('text', ''))
                new_entry['augmented'] = True
                new_entries_ml.append(new_entry)
            new_data_ml = np.array(new_entries_ml, dtype=object)

        out_ml_path = OUTPUT_ANNO_ROOT / f"{split}_info_ml.npy"
        np.save(out_ml_path, new_data_ml)
        print(f"  Saved ml version to {out_ml_path}")


def main():
    print("=== Augmenting How2Sign dataset (2x) ===")
    print(f"Feature root: {FEAT_ROOT}")
    print(f"Anno root: {ANNO_ROOT}")
    print(f"Output anno root: {OUTPUT_ANNO_ROOT}")

    OUTPUT_ANNO_ROOT.mkdir(parents=True, exist_ok=True)

    for split in ["train", "val", "test"]:
        print(f"\n--- Processing {split} ---")
        augment_split(split)

    # Verify
    print("\n=== Verification ===")
    for split in ["train", "val", "test"]:
        out_path = OUTPUT_ANNO_ROOT / f"{split}_info.npy"
        if not out_path.exists():
            print(f"{split}: NOT CREATED")
            continue
        raw = np.load(out_path, allow_pickle=True)
        if raw.shape == ():
            d = raw.item()
            total = len(d) - (1 if 'prefix' in d else 0)
        else:
            total = len(raw)
        print(f"{split}: {total} entries")

        # Show an augmented example
        if raw.shape == ():
            d = raw.item()
            for k in d:
                if k == 'prefix':
                    continue
                if isinstance(d[k], dict) and d[k].get('augmented'):
                    print(f"  Example augmented entry:")
                    print(f"    fileid: {d[k]['fileid']}")
                    print(f"    text (shuffled): {d[k]['text'][:80]}...")
                    if 'original_text' in d[k]:
                        print(f"    original_text: {d[k]['original_text'][:80]}...")
                    break
        else:
            for entry in raw:
                if entry.get('augmented'):
                    print(f"  Example augmented entry:")
                    print(f"    fileid: {entry['fileid']}")
                    print(f"    text (shuffled): {entry['text'][:80]}...")
                    break

    print("\nDone!")


if __name__ == "__main__":
    main()
