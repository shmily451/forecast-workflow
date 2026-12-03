"""Training utilities: seeding, early stopping, parameter counting."""
from __future__ import annotations

import os
import random

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Seed every RNG that can affect a run, including cuDNN."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def adjust_learning_rate(optimizer: torch.optim.Optimizer, epoch: int, learning_rate: float) -> None:
    """Cosine decay with a small floor, applied once per epoch."""
    floor = learning_rate * 0.05
    decayed = floor + 0.5 * (learning_rate - floor) * (1 + np.cos(np.pi * epoch / 100))
    for group in optimizer.param_groups:
        group["lr"] = decayed


def count_parameters(model: torch.nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


class EarlyStopping:
    """Stop training once the validation loss stops improving."""

    def __init__(self, patience: int = 5, min_delta: float = 0.0, verbose: bool = True):
        self.patience = patience
        self.min_delta = min_delta
        self.verbose = verbose
        self.best_score: float | None = None
        self.counter = 0
        self.early_stop = False

    def __call__(self, val_loss: float) -> None:
        if self.best_score is None or val_loss < self.best_score - self.min_delta:
            self.best_score = val_loss
            self.counter = 0
            return
        self.counter += 1
        if self.verbose:
            print(f"  early stopping: {self.counter}/{self.patience}")
        if self.counter >= self.patience:
            self.early_stop = True
