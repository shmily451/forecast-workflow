"""TSMixer: an all-MLP architecture for time series forecasting.

Reference: Chen et al., TMLR 2023. https://arxiv.org/abs/2303.06053

Blocks mix along the time axis and then along the channel axis, each with a
residual connection. This is a compact re-implementation: it keeps the temporal
and feature mixing structure of the official model without the optional
normalisation variants.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class ResBlock(nn.Module):
    def __init__(self, seq_len: int, channels: int, ff_dim: int, dropout: float):
        super().__init__()
        self.temporal = nn.Sequential(
            nn.Linear(seq_len, seq_len),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.feature = nn.Sequential(
            nn.Linear(channels, ff_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, channels),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.temporal(x.transpose(1, 2)).transpose(1, 2)
        return x + self.feature(x)


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        channels = getattr(configs, "enc_in", 3)
        ff_dim = getattr(configs, "d_model", 64)
        dropout = getattr(configs, "dropout", 0.2)
        layers = getattr(configs, "e_layers", 2)
        self.blocks = nn.ModuleList([ResBlock(self.seq_len, channels, ff_dim, dropout)
                                     for _ in range(layers)])
        self.projection = nn.Linear(self.seq_len, self.pred_len)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            x = block(x)
        x = self.projection(x.transpose(1, 2)).transpose(1, 2)
        return x[:, -self.pred_len:, :]
