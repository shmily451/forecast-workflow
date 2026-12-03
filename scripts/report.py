#!/usr/bin/env python3
"""Aggregate finished experiment runs into a Markdown report.

The results root is expected to contain one directory per run, normally named
``<model>_<setting>``. Each run directory may provide ``metrics.json``,
``metrics.npy`` (a ``dict`` or a 1-D array) and/or ``metrics.txt``.

Example
-------
    python report.py --results_dir results --models "DLinear,TSMixer" \
        --metric MAE --output reports/comparison.md
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

NUMERIC_KEYS = ("mae", "mse", "rmse", "mape", "ade", "fde")


def load_metrics(run_dir: Path) -> dict:
    """Read whatever metric artefacts a run directory provides."""
    metrics: dict = {}

    json_file = run_dir / "metrics.json"
    if json_file.is_file():
        try:
            metrics.update(json.loads(json_file.read_text()))
        except json.JSONDecodeError:
            pass

    npy_file = run_dir / "metrics.npy"
    if npy_file.is_file():
        try:
            payload = np.load(npy_file, allow_pickle=True)
            payload = payload.item() if payload.shape == () else payload
            if isinstance(payload, dict):
                metrics.update(payload)
            elif isinstance(payload, np.ndarray) and payload.ndim == 1:
                metrics.setdefault("mae", float(payload[0]))
                if payload.size > 1:
                    metrics.setdefault("mse", float(payload[1]))
        except (OSError, ValueError):
            pass

    txt_file = run_dir / "metrics.txt"
    if txt_file.is_file():
        metrics["_text"] = txt_file.read_text(errors="replace").strip()

    return metrics


def as_float(value) -> float | None:
    """Coerce a metric value to float, returning None when it is not numeric."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float, np.integer, np.floating)):
        number = float(value)
        return number if np.isfinite(number) else None
    if isinstance(value, str):
        try:
            number = float(value)
        except ValueError:
            return None
        return number if np.isfinite(number) else None
    return None


def pick(metrics: dict, key: str) -> float | None:
    """Case-insensitive metric lookup."""
    for candidate in (key, key.upper(), key.lower(), key.capitalize()):
        if candidate in metrics:
            return as_float(metrics[candidate])
    return None


def collect(results_dir: Path, models: list[str], pattern: str) -> list[dict]:
    rows = []
    for model in models:
        run_dirs = sorted(path for path in results_dir.glob(pattern.format(model=model))
                          if path.is_dir())
        if not run_dirs:
            rows.append({"model": model, "setting": "-", "metrics": {}, "found": False})
            continue
        for run_dir in run_dirs:
            rows.append({
                "model": model,
                "setting": run_dir.name,
                "metrics": load_metrics(run_dir),
                "found": True,
            })
    return rows


def render(rows: list[dict], metric: str) -> str:
    lines = [
        "# Time-series experiment report",
        "",
        f"Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
        "",
        f"Primary metric: **{metric.upper()}** (lower is better)",
        "",
        "| Model | Setting | " + " | ".join(key.upper() for key in NUMERIC_KEYS) + " |",
        "|---|---|" + "---|" * len(NUMERIC_KEYS),
    ]

    for row in rows:
        if not row["found"]:
            lines.append(f"| {row['model']} | _not found_ | " + " | ".join("-" for _ in NUMERIC_KEYS) + " |")
            continue
        cells = []
        for key in NUMERIC_KEYS:
            value = pick(row["metrics"], key)
            cells.append("-" if value is None else f"{value:.4f}")
        lines.append(f"| {row['model']} | {row['setting']} | " + " | ".join(cells) + " |")

    scored = [(row, pick(row["metrics"], metric)) for row in rows if row["found"]]
    scored = [(row, value) for row, value in scored if value is not None]
    if scored:
        best_row, best_value = min(scored, key=lambda item: item[1])
        lines += ["", f"Best {metric.upper()}: **{best_row['model']}** "
                      f"(`{best_row['setting']}`, {best_value:.4f})"]

    missing = [row["model"] for row in rows if not row["found"]]
    if missing:
        lines += ["", f"Missing runs: {', '.join(missing)}"]

    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Aggregate run metrics into Markdown")
    parser.add_argument("--results_dir", required=True, type=Path, help="root containing run directories")
    parser.add_argument("--models", required=True, help="comma-separated model names")
    parser.add_argument("--pattern", default="*_{model}_*",
                        help="glob template for run directories (default: *_{model}_*)")
    parser.add_argument("--metric", default="MAE", help="metric used to pick the best run")
    parser.add_argument("--output", type=Path, default=None, help="write Markdown here instead of stdout")
    args = parser.parse_args()

    if not args.results_dir.is_dir():
        print(f"error: results directory not found: {args.results_dir}", file=sys.stderr)
        return 2

    models = [model.strip() for model in args.models.split(",") if model.strip()]
    if not models:
        print("error: --models is empty", file=sys.stderr)
        return 64

    report = render(collect(args.results_dir, models, args.pattern), args.metric)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report)
        print(f"report written to {args.output}")
    else:
        print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
