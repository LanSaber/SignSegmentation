"""
Generate augmented preprocess annotations for How2Sign.
For each original entry, create an _01 version with shuffled pseudo gloss.
"""

import random
import numpy as np
from pathlib import Path
from collections import OrderedDict

random.seed(42)

ANNO_ROOT = Path("/home/nyuair/junyi/code/SpaMo_h2s/preprocess/how2sign")
OUTPUT_ROOT = Path("/home/nyuair/junyi/code/SpaMo_h2s/preprocess/how2sign_aug2x")
FEAT_ROOT = Path("/home/nyuair/118-data-003/spamo/how2sign/clip-vit-large-patch14_feat_How2Sign")


def shuffle_text(text: str) -> str:
    words = text.strip().split()
    random.shuffle(words)
    return ' '.join(words)


def augment_split(split: str):
    anno_path = ANNO_ROOT / f"{split}_info.npy"
    if not anno_path.exists():
        print(f"  {split}_info.npy not found, skip")
        return

    raw = np.load(anno_path, allow_pickle=True)

    # Build set of feature file prefixes for this split
    # Train: {fileid}_s2wrapping.npy
    # Val/Test: {fileid}_{start}_s2wrapping.npy
    # We collect all unique prefixes that match known fileids
    feat_dir = FEAT_ROOT / split
    existing_feat_prefixes = set()
    if feat_dir.exists():
        for f in feat_dir.glob("*_s2wrapping.npy"):
            if "_01_" in f.name:
                continue  # skip already-copied augmented files
            existing_feat_prefixes.add(f.name)
    print(f"  {split}: {len(existing_feat_prefixes)} feature files")

    # Handle dict format
    if raw.shape == ():
        data = raw.item()
        prefix = data.get('prefix', split)
        new_data = OrderedDict()
        new_data['prefix'] = prefix

        idx = 0
        orig_keys = sorted(k for k in data.keys() if k != 'prefix')

        # Add original entries
        for k in orig_keys:
            new_data[idx] = data[k]
            idx += 1

        # Add augmented entries
        aug_count = 0
        for k in orig_keys:
            entry = data[k]
            fileid = entry.get('fileid') or entry.get('id')
            if fileid not in existing_fileids:
                continue

            new_entry = dict(entry)
            new_entry['fileid'] = f"{fileid}_01"
            new_entry['folder'] = f"{fileid}_01"
            new_entry['text'] = shuffle_text(entry.get('text', ''))
            new_data[idx] = new_entry
            idx += 1
            aug_count += 1

        total = idx
        print(f"  {split}: {len(orig_keys)} orig + {aug_count} aug = {total} total")

    else:
        # Array format
        entries = list(raw)
        new_entries = list(entries)

        aug_count = 0
        for entry in entries:
            fileid = entry.get('fileid') or entry.get('id')
            if fileid not in existing_fileids:
                continue

            new_entry = dict(entry)
            new_entry['fileid'] = f"{fileid}_01"
            new_entry['folder'] = f"{fileid}_01"
            new_entry['text'] = shuffle_text(entry.get('text', ''))
            new_entries.append(new_entry)
            aug_count += 1

        total = len(new_entries)
        print(f"  {split}: {len(entries)} orig + {aug_count} aug = {total} total")
        new_data = np.array(new_entries, dtype=object)

    out_path = OUTPUT_ROOT / f"{split}_info.npy"
    np.save(out_path, new_data)
    print(f"  Saved {out_path}")

    # Also handle _ml version
    ml_path = ANNO_ROOT / f"{split}_info_ml.npy"
    if ml_path.exists():
        raw_ml = np.load(ml_path, allow_pickle=True)
        if raw_ml.shape == ():
            data_ml = raw_ml.item()
            new_data_ml = OrderedDict()
            new_data_ml['prefix'] = data_ml.get('prefix', prefix)
            idx = 0
            ml_keys = sorted(k for k in data_ml.keys() if k != 'prefix')
            for k in ml_keys:
                new_data_ml[idx] = data_ml[k]
                idx += 1
            for k in ml_keys:
                entry = data_ml[k]
                fileid = entry.get('fileid') or entry.get('id')
                if fileid not in existing_fileids:
                    continue
                new_entry = dict(entry)
                new_entry['fileid'] = f"{fileid}_01"
                new_entry['folder'] = f"{fileid}_01"
                new_entry['text'] = shuffle_text(entry.get('text', ''))
                new_data_ml[idx] = new_entry
                idx += 1
        else:
            new_entries_ml = list(raw_ml)
            for entry in list(raw_ml):
                fileid = entry.get('fileid') or entry.get('id')
                if fileid not in existing_fileids:
                    continue
                new_entry = dict(entry)
                new_entry['fileid'] = f"{fileid}_01"
                new_entry['folder'] = f"{fileid}_01"
                new_entry['text'] = shuffle_text(entry.get('text', ''))
                new_entries_ml.append(new_entry)
            new_data_ml = np.array(new_entries_ml, dtype=object)

        out_ml = OUTPUT_ROOT / f"{split}_info_ml.npy"
        np.save(out_ml, new_data_ml)
        print(f"  Saved {out_ml}")


def main():
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    print("=== Generating augmented annotations ===")

    for split in ["train", "val", "test"]:
        print(f"\n--- {split} ---")
        augment_split(split)

    # Verify
    print("\n=== Verification ===")
    for split in ["train", "val", "test"]:
        out_path = OUTPUT_ROOT / f"{split}_info.npy"
        if not out_path.exists():
            continue
        raw = np.load(out_path, allow_pickle=True)
        if raw.shape == ():
            d = raw.item()
            total = len(d) - (1 if 'prefix' in d else 0)
            # Show example
            for k in d:
                if k == 'prefix':
                    continue
                if isinstance(d[k], dict) and '_01' in str(d[k].get('fileid', '')):
                    print(f"\n{split} example augmented:")
                    print(f"  fileid: {d[k]['fileid']}")
                    print(f"  text (shuffled): {d[k]['text'][:100]}")
                    if 'original_text' in d[k]:
                        print(f"  original_text: {d[k]['original_text'][:100]}")
                    break
        else:
            total = len(raw)
            for e in raw:
                if '_01' in str(e.get('fileid', '')):
                    print(f"\n{split} example augmented:")
                    print(f"  fileid: {e['fileid']}")
                    print(f"  text (shuffled): {e['text'][:100]}")
                    break
        print(f"{split}: {total} total entries")

    print("\nDone!")


if __name__ == "__main__":
    main()
