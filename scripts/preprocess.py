#!/usr/bin/env python3
"""Build sliding-window datasets from a long-format CSV.

Output defaults to a compressed ``.npz`` with ``X`` [N, seq_len, F],
``Y`` [N, pred_len, F] and ``track_ids`` [N] — the exact format ``run.py``
expects. Windowing is shared with the loader, so both paths agree.

    python scripts/preprocess.py --input raw.csv --output data/demo.npz \
        --feature_cols x y z --seq_len 9 --pred_len 15 --stride 4
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_provider.data_loader import load_windows  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sliding-window dataset builder")
    parser.add_argument("--input", required=True, type=Path, help="input CSV path")
    parser.add_argument("--output", required=True, type=Path, help="output .npz or .csv path")
    parser.add_argument("--feature_cols", nargs="+", default=["x", "y", "z"])
    parser.add_argument("--id_col", default="track_id")
    parser.add_argument("--time_col", default="time")
    parser.add_argument("--seq_len", type=int, default=96)
    parser.add_argument("--pred_len", type=int, default=96)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--min_track_len", type=int, default=None)
    parser.add_argument("--report", type=Path, default=None, help="write a JSON summary here")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.input.is_file():
        print(f"error: input not found: {args.input}", file=sys.stderr)
        return 2

    try:
        features, targets, track_ids, stats = load_windows(
            args.input,
            feature_cols=args.feature_cols,
            id_col=args.id_col,
            time_col=args.time_col or None,
            seq_len=args.seq_len,
            pred_len=args.pred_len,
            stride=args.stride,
            min_track_len=args.min_track_len,
        )
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.suffix == ".csv":
        pd.DataFrame({
            "track_id": track_ids,
            "x": [row.tolist() for row in features],
            "y": [row.tolist() for row in targets],
        }).to_csv(args.output, index=False)
    else:
        np.savez_compressed(args.output, X=features, Y=targets, track_ids=track_ids)

    stats.update({
        "output": str(args.output),
        "feature_cols": args.feature_cols,
        "seq_len": args.seq_len,
        "pred_len": args.pred_len,
        "stride": args.stride,
    })
    print(json.dumps(stats, indent=2))
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
