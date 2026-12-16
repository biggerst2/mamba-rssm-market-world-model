"""Utilities for frozen r_t sequence artifacts.

The project historically duplicated these helpers inside several experiment
scripts and then imported them via `exec()`. Keeping them in-package makes the
artifact flow explicit and versionable.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterable, List, Tuple

import numpy as np
import torch

logger = logging.getLogger(__name__)


def load_split_dates(split_dir: Path | str, split_name: str) -> List[str]:
    """Load YYYYMMDD dates from a split file."""
    path = Path(split_dir) / f"split_{split_name}.txt"
    with open(path) as f:
        return [line.strip() for line in f if line.strip()]


def load_rt_sequences(
    dates: Iterable[str],
    rt_dir: Path | str,
    max_seq_len: int = 0,
    r_dim: int = 128,
) -> Tuple[torch.Tensor, int]:
    """Load raw r_t sequences from per-day `.npz` files.

    Args:
        dates: Trading dates in YYYYMMDD format.
        rt_dir: Directory containing `{date}_rt.npz`.
        max_seq_len: If > 0, split long sequences into fixed-length windows
            with 50% overlap.
        r_dim: Expected representation dimensionality.

    Returns:
        `(sequences, n_loaded)` where `sequences` is `(N, T, r_dim)`.
    """
    rt_dir = Path(rt_dir)
    all_seqs = []
    n_loaded = 0

    for date_str in dates:
        path = rt_dir / f"{date_str}_rt.npz"
        if not path.exists():
            continue

        data = np.load(path)
        r_t = data["r_t"]

        if len(r_t) < 2:
            continue
        if r_t.shape[1] != r_dim:
            logger.warning(
                "Skipping %s: expected dim %d, got %d",
                date_str,
                r_dim,
                r_t.shape[1],
            )
            continue

        if max_seq_len > 0:
            stride = max(1, max_seq_len // 2)
            for start in range(0, len(r_t) - max_seq_len + 1, stride):
                chunk = r_t[start : start + max_seq_len]
                if len(chunk) == max_seq_len:
                    all_seqs.append(chunk)
        else:
            all_seqs.append(r_t)

        n_loaded += 1

    if not all_seqs:
        return torch.empty(0, 0, r_dim), 0

    if max_seq_len > 0:
        stacked = np.stack(all_seqs, axis=0)
    else:
        max_len = max(len(seq) for seq in all_seqs)
        padded = np.zeros((len(all_seqs), max_len, r_dim), dtype=np.float32)
        for i, seq in enumerate(all_seqs):
            padded[i, : len(seq)] = seq
        stacked = padded

    return torch.from_numpy(stacked).float(), n_loaded
