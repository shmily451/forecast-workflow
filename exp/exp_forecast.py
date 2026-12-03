"""Training and evaluation loop for long-term forecasting."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch import optim
from torch.utils.data import DataLoader

from data_provider.data_factory import data_provider
from models import get_model
from utils.metrics import compute_all, per_horizon_mae
from utils.tools import EarlyStopping, adjust_learning_rate, count_parameters


class Exp_Forecast:
    def __init__(self, args):
        self.args = args
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() and not args.no_cuda else "cpu")
        self.result_dir = Path(args.output_dir) / "results" / args.setting
        self.checkpoint_dir = Path(args.output_dir) / "checkpoints" / args.setting

    def _build_model(self) -> nn.Module:
        return get_model(self.args.model)(self.args).float().to(self.device)

    def _validate(self, model: nn.Module, loader: DataLoader,
                  criterion: nn.Module) -> float:
        model.eval()
        total, count = 0.0, 0
        with torch.no_grad():
            for features, targets in loader:
                features = features.to(self.device)
                targets = targets.to(self.device)
                loss = criterion(model(features), targets)
                total += loss.item() * len(features)
                count += len(features)
        return total / max(count, 1)

    def _inference(self, model: nn.Module, loader: DataLoader) -> tuple[np.ndarray, np.ndarray]:
        model.eval()
        predictions, truths = [], []
        with torch.no_grad():
            for features, targets in loader:
                output = model(features.to(self.device))
                predictions.append(output.cpu().numpy())
                truths.append(targets.numpy())
        return np.concatenate(predictions), np.concatenate(truths)

    def train(self) -> dict:
        args = self.args
        print(f"setting: {args.setting}")
        _, train_loader = data_provider(args, "train")
        _, val_loader = data_provider(args, "val")

        model = self._build_model()
        print(f"model: {args.model}, parameters: {count_parameters(model):,}")

        optimizer = optim.Adam(model.parameters(), lr=args.learning_rate)
        criterion = nn.MSELoss()
        early_stopping = EarlyStopping(patience=args.patience, verbose=args.verbose)

        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        checkpoint = self.checkpoint_dir / "checkpoint.pth"
        best_loss = float("inf")
        started = time.time()

        for epoch in range(args.train_epochs):
            model.train()
            running = 0.0
            for features, targets in train_loader:
                features = features.to(self.device)
                targets = targets.to(self.device)
                optimizer.zero_grad()
                loss = criterion(model(features), targets)
                loss.backward()
                optimizer.step()
                running += loss.item() * len(features)
            train_loss = running / len(train_loader.dataset)

            val_loss = self._validate(model, val_loader, criterion)
            if args.verbose:
                print(f"epoch {epoch + 1}/{args.train_epochs} "
                      f"train_loss={train_loss:.6f} val_loss={val_loss:.6f}")

            if val_loss < best_loss:
                best_loss = val_loss
                torch.save(model.state_dict(), checkpoint)

            early_stopping(val_loss)
            if early_stopping.early_stop:
                print(f"early stopping at epoch {epoch + 1}")
                break
            adjust_learning_rate(optimizer, epoch, args.learning_rate)

        elapsed = time.time() - started
        model.load_state_dict(torch.load(checkpoint, map_location=self.device))
        metrics = self.test(model, train_seconds=elapsed)
        return metrics

    def test(self, model: nn.Module | None = None, train_seconds: float | None = None) -> dict:
        args = self.args
        if model is None:
            model = self._build_model()
            checkpoint = self.checkpoint_dir / "checkpoint.pth"
            if not checkpoint.is_file():
                raise FileNotFoundError(
                    f"checkpoint not found: {checkpoint}; train first or fix --output_dir")
            model.load_state_dict(torch.load(checkpoint, map_location=self.device))

        _, test_loader = data_provider(args, "test")
        predictions, truths = self._inference(model, test_loader)
        metrics = compute_all(predictions, truths)
        metrics["test_mae_per_horizon"] = per_horizon_mae(predictions, truths)

        self.result_dir.mkdir(parents=True, exist_ok=True)
        np.save(self.result_dir / "pred.npy", predictions)
        np.save(self.result_dir / "true.npy", truths)
        (self.result_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

        summary = {
            "setting": args.setting,
            "model": args.model,
            "parameters": count_parameters(model),
            "seq_len": args.seq_len,
            "pred_len": args.pred_len,
            "seed": args.seed,
            "device": str(self.device),
            "train_seconds": round(train_seconds, 1) if train_seconds is not None else None,
            "metrics": metrics,
        }
        (self.result_dir / "summary.json").write_text(json.dumps(summary, indent=2))

        print(json.dumps({key: round(value, 4) if isinstance(value, float) else value
                          for key, value in metrics.items()
                          if key != "test_mae_per_horizon"}, indent=2))
        print(f"artifacts: {self.result_dir}")
        return metrics
