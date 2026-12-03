"""Data loading entry point, mirroring Time-Series-Library's ``data_provider``.

``build_splits(args)`` reads the dataset once and returns three window arrays;
``data_provider(args, flag)`` wraps one split in a ``WindowDataset`` plus a
``DataLoader``.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from torch.utils.data import DataLoader

from data_provider.data_loader import WindowDataset, load_windows, split_masks

_CACHE: dict[tuple, dict[str, tuple[np.ndarray, np.ndarray]]] = {}


def _cache_key(args) -> tuple:
    path = Path(args.data_path)
    stamp = path.stat().st_mtime_ns if path.is_file() else 0
    return (
        str(path.resolve()), stamp,
        tuple(args.feature_cols), args.id_col, args.time_col,
        args.seq_len, args.pred_len, args.stride,
        tuple(args.split_ratios), args.seed,
    )


def build_splits(args) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Return ``{'train'|'val'|'test': (X, Y)}`` with a per-process cache."""
    key = _cache_key(args)
    if key in _CACHE:
        return _CACHE[key]

    features, targets, track_ids, stats = load_windows(
        args.data_path,
        feature_cols=args.feature_cols,
        id_col=args.id_col,
        time_col=args.time_col or None,
        seq_len=args.seq_len,
        pred_len=args.pred_len,
        stride=args.stride,
        min_track_len=args.min_track_len,
    )
    masks = split_masks(track_ids, tuple(args.split_ratios), args.seed)

    splits = {}
    for flag, mask in masks.items():
        if not mask.any():
            raise ValueError(
                f"split '{flag}' is empty ({stats}); increase the number of tracks")
        splits[flag] = (features[mask], targets[mask])

    _CACHE[key] = splits
    return splits


def data_provider(args, flag: str) -> tuple[WindowDataset, DataLoader]:
    """Build the dataset and loader for ``train``/``val``/``test``."""
    if flag not in {"train", "val", "test"}:
        raise ValueError(f"unknown split '{flag}'")
    features, targets = build_splits(args)[flag]
    dataset = WindowDataset(features, targets)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=flag == "train",
        drop_last=False,
        num_workers=0,
    )
    print(f"  {flag}: {len(dataset)} windows, {len(loader)} batches")
    return dataset, loader
