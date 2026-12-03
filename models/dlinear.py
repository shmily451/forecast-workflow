"""DLinear: decomposition + linear mapping (Zeng et al., AAAI 2023).

Reference: Are Transformers Effective for Time Series Forecasting?
https://arxiv.org/abs/2205.13504

Input ``[B, L, C]`` -> output ``[B, H, C]``. The series is split into a moving
average trend and a residual seasonal part, each projected by one linear layer.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class MovingAverage(nn.Module):
    """Centred moving average with edge padding, so length is preserved."""

    def __init__(self, kernel_size: int):
        super().__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, L, C] -> pad both ends so AvgPool1d keeps L
        pad = (self.kernel_size - 1) // 2
        left = pad
        right = self.kernel_size - 1 - pad
        front = x[:, :1, :].repeat(1, left, 1)
        end = x[:, -1:, :].repeat(1, right, 1)
        padded = torch.cat([front, x, end], dim=1)
        return self.avg(padded.permute(0, 2, 1)).permute(0, 2, 1)


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.channels = getattr(configs, "enc_in", 3)
        kernel = getattr(configs, "moving_avg", 3)
        self.decomposition = MovingAverage(kernel)
        self.linear_seasonal = nn.Linear(self.seq_len, self.pred_len)
        self.linear_trend = nn.Linear(self.seq_len, self.pred_len)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        trend = self.decomposition(x)
        seasonal = x - trend
        seasonal = self.linear_seasonal(seasonal.permute(0, 2, 1)).permute(0, 2, 1)
        trend = self.linear_trend(trend.permute(0, 2, 1)).permute(0, 2, 1)
        return (seasonal + trend)[:, -self.pred_len:, :]
