"""Metric implementations shared by the training loop and the report tool."""
from __future__ import annotations

import numpy as np


def mae(pred: np.ndarray, true: np.ndarray) -> float:
    return float(np.mean(np.abs(pred - true)))


def mse(pred: np.ndarray, true: np.ndarray) -> float:
    return float(np.mean((pred - true) ** 2))


def rmse(pred: np.ndarray, true: np.ndarray) -> float:
    return float(np.sqrt(mse(pred, true)))


def mape(pred: np.ndarray, true: np.ndarray, eps: float = 1e-8) -> float:
    return float(np.mean(np.abs(pred - true) / np.maximum(np.abs(true), eps)))


def mspe(pred: np.ndarray, true: np.ndarray, eps: float = 1e-8) -> float:
    return float(np.mean(((pred - true) / np.maximum(np.abs(true), eps)) ** 2))


def ade(pred: np.ndarray, true: np.ndarray) -> float:
    """Average displacement error: mean L2 distance over all predicted steps.

    Expects ``[N, H, F]``; the whole feature vector is treated as the state, so
    for position-only data this is the usual mean displacement.
    """
    if pred.ndim != 3:
        raise ValueError(f"expected [N, H, F], got {pred.shape}")
    return float(np.mean(np.linalg.norm(pred - true, axis=-1)))


def fde(pred: np.ndarray, true: np.ndarray) -> float:
    """Final displacement error: L2 distance at the last predicted step."""
    if pred.ndim != 3:
        raise ValueError(f"expected [N, H, F], got {pred.shape}")
    return float(np.mean(np.linalg.norm(pred[:, -1] - true[:, -1], axis=-1)))


def compute_all(pred: np.ndarray, true: np.ndarray) -> dict[str, float]:
    """All metrics for one split, on the caller's scale."""
    pred = np.asarray(pred, dtype=np.float64)
    true = np.asarray(true, dtype=np.float64)
    if pred.shape != true.shape:
        raise ValueError(f"shape mismatch: {pred.shape} vs {true.shape}")
    return {
        "mae": mae(pred, true),
        "mse": mse(pred, true),
        "rmse": rmse(pred, true),
        "mape": mape(pred, true),
        "mspe": mspe(pred, true),
        "ade": ade(pred, true),
        "fde": fde(pred, true),
    }


def per_horizon_mae(pred: np.ndarray, true: np.ndarray) -> list[float]:
    """MAE at each forecast step, for horizon curves in reports."""
    errors = np.abs(np.asarray(pred, dtype=np.float64) - np.asarray(true, dtype=np.float64))
    if errors.ndim != 3:
        raise ValueError(f"expected [N, H, F], got {errors.shape}")
    return [float(value) for value in errors.mean(axis=(0, 2))]
