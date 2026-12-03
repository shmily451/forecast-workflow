"""Reference models used by ``run.py``.

Each model follows the same contract as the upstream Time-Series-Library:
``Model(configs)`` with ``forward(x)`` taking ``[B, seq_len, C]`` and returning
``[B, pred_len, C]``. Models here are deliberately small; they exist so the
workflow runs end to end without vendoring a model zoo.
"""
from __future__ import annotations

from models.dlinear import Model as DLinear
from models.tsmixer import Model as TSMixer

MODEL_REGISTRY = {
    "DLinear": DLinear,
    "TSMixer": TSMixer,
}


def get_model(name: str):
    """Look up a model class by name, with a helpful error."""
    if name not in MODEL_REGISTRY:
        available = ", ".join(sorted(MODEL_REGISTRY))
        raise KeyError(f"unknown model '{name}'; available: {available}")
    return MODEL_REGISTRY[name]


__all__ = ["MODEL_REGISTRY", "DLinear", "TSMixer", "get_model"]
