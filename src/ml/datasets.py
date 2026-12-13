"""Ultra-fast RAM-cacheable PyTorch Dataset with physics-safe MRI augmentations."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src.preprocess.curate import TARGET_COLUMNS

# Build exact Left <-> Right target swap permutation for anatomically safe horizontal Axial flips
_LR_SWAP_IDX: list[int] = []
for _col in TARGET_COLUMNS:
    if _col.startswith("left_"):
        _LR_SWAP_IDX.append(TARGET_COLUMNS.index("right_" + _col[len("left_") :]))
    elif _col.startswith("right_"):
        _LR_SWAP_IDX.append(TARGET_COLUMNS.index("left_" + _col[len("right_") :]))
    else:
        _LR_SWAP_IDX.append(TARGET_COLUMNS.index(_col))

LR_SWAP_PERM = np.asarray(_LR_SWAP_IDX, dtype=np.int64)


class LumbarMultiViewDataset(Dataset[dict[str, Any]]):
    """Loads pre-extracted RAS-canonical 2.5D stacks (`sag_t2`, `sag_t1`, `ax_t2`) + 25 labels.

    Supports optional `preload_ram=True`: ~1.0 GB fits cleanly inside Colab High-RAM / M4 Pro
    24 GB unified memory for zero disk I/O latency across training epochs!
    """

    def __init__(
        self,
        cache_dir: Path,
        split: str,
        augment: bool = False,
        preload_ram: bool = False,
        max_samples: int | None = None,
        seed: int = 42,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.split = split
        self.augment = augment
        self.rng = np.random.default_rng(seed)

        idx_df = pd.read_parquet(self.cache_dir / "ml_index.parquet")
        sub = idx_df[idx_df["split"] == split].sort_values("study_id").reset_index(drop=True)
        if max_samples is not None:
            sub = sub.iloc[:max_samples].reset_index(drop=True)

        self.study_ids: list[str] = sub["study_id"].astype(str).tolist()
        self.paths: list[Path] = [self.cache_dir / str(p) for p in sub["npz_relpath"]]

        self._ram_cache: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] | None = None
        if preload_ram:
            self._ram_cache = [self._read_npz(p) for p in self.paths]

    @staticmethod
    def _read_npz(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        with np.load(path) as data:
            return (
                data["sag_t2"].copy(),
                data["sag_t1"].copy(),
                data["ax_t2"].copy(),
                data["labels"].astype(np.int64),
            )

    def __len__(self) -> int:
        return len(self.study_ids)

    def _augment_stack(self, arr: np.ndarray) -> np.ndarray:
        """Apply fast intensity/contrast/gamma jitter + small spatial shift (scanner domain robustness)."""
        out = arr
        # Contrast & brightness jitter
        if self.rng.random() < 0.7:
            gain = float(self.rng.uniform(0.85, 1.18))
            bias = float(self.rng.uniform(-0.08, 0.08))
            out = np.clip((out - 0.5) * gain + 0.5 + bias, 0.0, 1.0)
        # Small spatial translation (+/- 5% pixels)
        if self.rng.random() < 0.5:
            dy = int(self.rng.integers(-10, 11))
            dx = int(self.rng.integers(-10, 11))
            out = np.roll(out, shift=(dy, dx), axis=(1, 2))
        # Subtle Gaussian sensor noise
        if self.rng.random() < 0.35:
            noise = self.rng.normal(0.0, 0.02, size=out.shape).astype(np.float32)
            out = np.clip(out + noise, 0.0, 1.0)
        return out

    def __getitem__(self, idx: int) -> dict[str, Any]:
        if self._ram_cache is not None:
            s2_u8, s1_u8, ax_u8, labels = self._ram_cache[idx]
            labels = labels.copy()
        else:
            s2_u8, s1_u8, ax_u8, labels = self._read_npz(self.paths[idx])

        s2 = s2_u8.astype(np.float32) * (1.0 / 255.0)
        s1 = s1_u8.astype(np.float32) * (1.0 / 255.0)
        ax = ax_u8.astype(np.float32) * (1.0 / 255.0)

        if self.augment:
            s2 = self._augment_stack(s2)
            s1 = self._augment_stack(s1)
            ax = self._augment_stack(ax)
            # Anatomically exact Left <-> Right symmetry augmentation:
            # Reverses Sagittal slice order (+R -> -R), flips Axial horizontally, AND swaps Left/Right labels!
            if self.rng.random() < 0.5:
                s2 = s2[::-1].copy()
                s1 = s1[::-1].copy()
                ax = ax[:, :, ::-1].copy()
                labels = labels[LR_SWAP_PERM]

        return {
            "study_id": self.study_ids[idx],
            "sag_t2": torch.from_numpy(s2),
            "sag_t1": torch.from_numpy(s1),
            "ax_t2": torch.from_numpy(ax),
            "labels": torch.from_numpy(labels),
        }


def load_split_labels(cache_dir: Path, split: str) -> tuple[list[str], np.ndarray]:
    """Fast load of `(study_ids, y_true (N, 25))` without touching image tensors (for Baseline 0)."""
    cache_path = Path(cache_dir)
    idx_df = pd.read_parquet(cache_path / "ml_index.parquet")
    sub = idx_df[idx_df["split"] == split].sort_values("study_id").reset_index(drop=True)
    study_ids = sub["study_id"].astype(str).tolist()
    y_list = []
    for rel in sub["npz_relpath"]:
        with np.load(cache_path / str(rel)) as d:
            y_list.append(d["labels"].astype(np.int64))
    return study_ids, np.stack(y_list, axis=0)
