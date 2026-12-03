"""Window construction and the PyTorch dataset used by every model."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


def _windows_from_frame(
    frame: pd.DataFrame,
    feature_cols: list[str],
    id_col: str,
    time_col: str | None,
    seq_len: int,
    pred_len: int,
    stride: int,
    min_track_len: int | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    window = seq_len + pred_len
    minimum = min_track_len if min_track_len is not None else window

    values = frame[feature_cols].to_numpy(dtype=np.float64)
    finite = np.isfinite(values).all(axis=1)
    frame = frame.loc[finite]
    dropped_nonfinite = int((~finite).sum())

    features, targets, track_ids = [], [], []
    dropped_tracks = 0
    for track_id, group in frame.groupby(id_col, sort=False):
        if time_col:
            group = group.sort_values(time_col, kind="mergesort")
        track = group[feature_cols].to_numpy(dtype=np.float64)
        if len(track) < max(minimum, window):
            dropped_tracks += 1
            continue
        for start in range(0, len(track) - window + 1, stride):
            features.append(track[start:start + seq_len])
            targets.append(track[start + seq_len:start + window])
            track_ids.append(track_id)

    if not features:
        raise ValueError(
            f"no windows produced ({dropped_tracks} tracks dropped); "
            f"need at least {max(minimum, window)} points per track")

    stats = {
        "rows_kept": int(len(frame)),
        "rows_dropped_nonfinite": dropped_nonfinite,
        "tracks_used": int(len({*track_ids})),
        "tracks_dropped_short": dropped_tracks,
        "windows": len(features),
    }
    return (np.asarray(features), np.asarray(targets),
            np.asarray(track_ids), stats)


def load_windows(
    path: str | Path,
    *,
    feature_cols: list[str] | None = None,
    id_col: str = "track_id",
    time_col: str | None = "time",
    seq_len: int = 96,
    pred_len: int = 96,
    stride: int = 1,
    min_track_len: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Build ``(X, Y, track_ids)`` from an ``.npz`` archive or a long CSV.

    ``.npz`` must contain ``X`` and ``Y`` (optionally ``track_ids``); anything
    else is parsed as a long-format CSV grouped by ``id_col``.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"data file not found: {path}")

    if path.suffix == ".npz":
        archive = np.load(path)
        features = archive["X"]
        targets = archive["Y"]
        track_ids = archive["track_ids"] if "track_ids" in archive else \
            np.arange(len(features))
        stats = {"source": "npz", "windows": len(features)}
        return features, targets, track_ids, stats

    frame = pd.read_csv(path)
    missing = [column for column in [id_col, *(feature_cols or [])] if column not in frame.columns]
    if missing:
        raise ValueError(f"missing columns {missing}; available: {list(frame.columns)}")
    return _windows_from_frame(
        frame, feature_cols or ["x", "y", "z"], id_col, time_col,
        seq_len, pred_len, stride, min_track_len)


class WindowDataset(Dataset):
    """A pair of ``[N, seq_len, F]`` and ``[N, pred_len, F]`` float arrays."""

    def __init__(self, features: np.ndarray, targets: np.ndarray):
        if len(features) != len(targets):
            raise ValueError(f"length mismatch: {len(features)} vs {len(targets)}")
        self.features = torch.from_numpy(np.asarray(features, dtype=np.float32))
        self.targets = torch.from_numpy(np.asarray(targets, dtype=np.float32))

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.features[index], self.targets[index]


def split_masks(
    track_ids: np.ndarray,
    ratios: tuple[float, float, float] = (0.7, 0.15, 0.15),
    seed: int = 2021,
) -> dict[str, np.ndarray]:
    """Boolean masks over windows, split by track to prevent leakage.

    Windows from one track never appear in two splits, because consecutive
    windows overlap heavily and a window-level split would leak the target.
    """
    unique = np.unique(track_ids)
    if len(unique) < 3:
        raise ValueError(
            f"track-based split needs at least 3 tracks, got {len(unique)}; "
            "add tracks or build a split file yourself")
    if not np.isclose(sum(ratios), 1.0):
        raise ValueError(f"split ratios must sum to 1, got {sum(ratios)}")

    rng = np.random.default_rng(seed)
    order = rng.permutation(unique)
    count = len(order)
    train_end = max(1, int(round(count * ratios[0])))
    val_end = min(count - 1, train_end + max(1, int(round(count * ratios[1]))))

    groups = {
        "train": set(order[:train_end].tolist()),
        "val": set(order[train_end:val_end].tolist()),
        "test": set(order[val_end:].tolist()),
    }
    return {name: np.isin(track_ids, list(ids)) for name, ids in groups.items()}
