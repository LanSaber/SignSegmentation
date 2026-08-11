"""Safe JSONL-backed data loading for the PHOENIX CTC baseline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST_ROOT = Path(
    "/media/cvpr/haomian/data/SOKE_FLOW/phoenix_upper_smplx/meta"
)
DEFAULT_FEATURE_ROOT = PROJECT_ROOT / "assets" / "features" / "phoenix_smplx_rot6d"
DEFAULT_FEATURE_POSTFIX = "_smplx_rot6d"
BLANK_TOKEN = "<blank>"


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, raw in enumerate(handle, start=1):
            raw = raw.strip()
            if not raw:
                continue
            try:
                row = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_number}: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"Expected an object at {path}:{line_number}")
            rows.append(row)
    return rows


def gloss_tokens(value: Any) -> List[str]:
    return [token for token in str(value or "").strip().split() if token]


def build_gloss_vocab(
    manifest_root: Path,
    train_split: str = "train",
) -> Dict[str, Any]:
    manifest_path = Path(manifest_root) / f"manifest_{train_split}.jsonl"
    tokens = sorted(
        {
            token
            for row in read_jsonl(manifest_path)
            for token in gloss_tokens(row.get("gloss"))
        }
    )
    if not tokens:
        raise ValueError(f"No gloss tokens found in {manifest_path}")
    id_to_gloss = [BLANK_TOKEN, *tokens]
    return {
        "blank_id": 0,
        "blank_token": BLANK_TOKEN,
        "gloss_to_id": {token: index for index, token in enumerate(id_to_gloss) if index},
        "id_to_gloss": id_to_gloss,
        "vocab_size_with_blank": len(id_to_gloss),
        "source_manifest": str(manifest_path),
    }


def save_vocab(path: Path, vocab: Dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(vocab, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def load_vocab(path: Path) -> Dict[str, Any]:
    vocab = json.loads(Path(path).read_text(encoding="utf-8"))
    required = {"blank_id", "gloss_to_id", "id_to_gloss", "vocab_size_with_blank"}
    missing = required.difference(vocab)
    if missing:
        raise ValueError(f"Vocabulary {path} is missing: {sorted(missing)}")
    if int(vocab["blank_id"]) != 0:
        raise ValueError("The CTC baseline requires blank_id=0")
    return vocab


def minimum_ctc_timesteps(labels: Sequence[int]) -> int:
    """Shortest valid CTC path, including blanks between identical neighbors."""
    repeats = sum(left == right for left, right in zip(labels, labels[1:]))
    return len(labels) + repeats


class PhoenixGlossDataset(Dataset):
    """PHOENIX glosses paired with standardized, frame-aligned rot6d features."""

    def __init__(
        self,
        manifest_root: Path,
        feature_root: Path,
        split: str,
        vocab: Dict[str, Any],
        feature_postfix: str = DEFAULT_FEATURE_POSTFIX,
        max_frames: int = 0,
        drop_oov: bool = True,
        drop_infeasible: bool = True,
        limit: int = 0,
    ) -> None:
        self.manifest_root = Path(manifest_root)
        self.feature_root = Path(feature_root)
        self.split = str(split)
        self.vocab = vocab
        self.feature_postfix = str(feature_postfix)
        self.max_frames = int(max_frames)
        self.drop_oov = bool(drop_oov)
        self.drop_infeasible = bool(drop_infeasible)
        self.gloss_to_id = {str(k): int(v) for k, v in vocab["gloss_to_id"].items()}
        self.skipped: List[Dict[str, Any]] = []

        manifest_path = self.manifest_root / f"manifest_{self.split}.jsonl"
        rows = read_jsonl(manifest_path)
        self.items: List[Dict[str, Any]] = []
        seen_names = set()
        for row in rows:
            name = str(row.get("name", ""))
            if not name or Path(name).name != name:
                raise ValueError(f"Unsafe or empty PHOENIX sequence name: {name!r}")
            if name in seen_names:
                raise ValueError(f"Duplicate sequence name in {manifest_path}: {name}")
            seen_names.add(name)

            tokens = gloss_tokens(row.get("gloss"))
            if not tokens:
                self.skipped.append({"name": name, "reason": "empty_gloss"})
                continue
            oov = [token for token in tokens if token not in self.gloss_to_id]
            labels = [self.gloss_to_id.get(token, -1) for token in tokens]
            if oov and self.drop_oov:
                self.skipped.append({"name": name, "reason": "oov", "tokens": oov})
                continue

            feature_path = (
                self.feature_root
                / self.split
                / f"{name}{self.feature_postfix}.npy"
            )
            if not feature_path.is_file():
                raise FileNotFoundError(f"Missing PHOENIX feature: {feature_path}")
            source_frames = int(row.get("num_frames", 0))
            inferred_frames = (
                min(source_frames, self.max_frames) if self.max_frames > 0 else source_frames
            )
            valid_labels = [label for label in labels if label >= 0]
            if (
                not oov
                and inferred_frames < minimum_ctc_timesteps(valid_labels)
                and self.drop_infeasible
            ):
                self.skipped.append(
                    {
                        "name": name,
                        "reason": "ctc_infeasible",
                        "frames": inferred_frames,
                        "minimum": minimum_ctc_timesteps(valid_labels),
                    }
                )
                continue
            self.items.append(
                {
                    **row,
                    "name": name,
                    "tokens": tokens,
                    "labels": labels,
                    "oov": oov,
                    "feature_path": feature_path,
                    "source_frames": source_frames,
                }
            )

        if limit > 0:
            self.items = self.items[: int(limit)]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        item = self.items[index]
        feature = np.asarray(
            np.load(item["feature_path"], allow_pickle=False), dtype=np.float32
        )
        if feature.ndim != 2:
            raise ValueError(f"Expected [T,D] at {item['feature_path']}, got {feature.shape}")
        expected = int(item["source_frames"])
        if feature.shape[0] != expected:
            raise ValueError(
                f"Frame mismatch for {item['name']}: manifest={expected}, feature={feature.shape[0]}"
            )
        if not np.isfinite(feature).all():
            raise ValueError(f"Non-finite feature values at {item['feature_path']}")
        source_frames = int(feature.shape[0])
        if self.max_frames > 0:
            feature = feature[: self.max_frames]
        return {
            "index": index,
            "name": item["name"],
            "gloss": str(item.get("gloss", "")),
            "tokens": list(item["tokens"]),
            "labels": list(item["labels"]),
            "oov": list(item["oov"]),
            "feature": torch.from_numpy(np.ascontiguousarray(feature)).float(),
            "frame_length": int(feature.shape[0]),
            "source_frames": source_frames,
            "fps": float(item.get("fps", 20.0)),
            "manifest_row": {
                key: value
                for key, value in item.items()
                if key not in {"feature_path", "tokens", "labels", "oov"}
            },
        }

    def summary(self) -> Dict[str, Any]:
        reasons: Dict[str, int] = {}
        for row in self.skipped:
            reason = str(row["reason"])
            reasons[reason] = reasons.get(reason, 0) + 1
        return {
            "split": self.split,
            "items": len(self.items),
            "skipped": len(self.skipped),
            "skip_reasons": reasons,
            "max_frames": self.max_frames,
        }


def _pad_features(batch: Sequence[Dict[str, Any]]) -> Tuple[torch.Tensor, torch.Tensor]:
    if not batch:
        raise ValueError("Cannot collate an empty batch")
    lengths = torch.tensor([item["frame_length"] for item in batch], dtype=torch.long)
    max_length = int(lengths.max().item())
    feature_dim = int(batch[0]["feature"].shape[-1])
    features = torch.zeros(len(batch), max_length, feature_dim, dtype=torch.float32)
    for index, item in enumerate(batch):
        length = int(item["frame_length"])
        if item["feature"].shape[-1] != feature_dim:
            raise ValueError("Feature dimensions differ within a batch")
        features[index, :length] = item["feature"]
    return features, lengths


def collate_ctc(batch: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    features, lengths = _pad_features(batch)
    if any(item["oov"] for item in batch):
        raise ValueError("CTC training batches cannot contain OOV glosses")
    targets = [torch.tensor(item["labels"], dtype=torch.long) for item in batch]
    target_lengths = torch.tensor([len(target) for target in targets], dtype=torch.long)
    for frame_length, target in zip(lengths.tolist(), targets):
        if frame_length < minimum_ctc_timesteps(target.tolist()):
            raise ValueError(
                f"Infeasible CTC item: frames={frame_length}, labels={target.tolist()}"
            )
    return {
        "features": features,
        "frame_lengths": lengths,
        "targets": torch.cat(targets, dim=0),
        "target_lengths": target_lengths,
        "target_sequences": [target.tolist() for target in targets],
        "names": [item["name"] for item in batch],
    }


def collate_alignment(batch: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    features, lengths = _pad_features(batch)
    return {
        "features": features,
        "frame_lengths": lengths,
        "items": list(batch),
    }
