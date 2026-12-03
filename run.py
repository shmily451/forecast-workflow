#!/usr/bin/env python3
"""Single entry point for forecasting experiments.

The CLI mirrors the Time-Series-Library convention so existing shell snippets
transfer directly:

    python run.py --task_name long_term_forecast --is_training 1 \
        --model DLinear --data_path data/demo.npz \
        --seq_len 9 --label_len 0 --pred_len 15 \
        --batch_size 64 --learning_rate 1e-3 --train_epochs 30
"""
from __future__ import annotations

import argparse
import sys

from exp.exp_forecast import Exp_Forecast
from utils.tools import set_seed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Forecasting experiment runner")

    # task / mode
    parser.add_argument("--task_name", default="long_term_forecast",
                        choices=["long_term_forecast"], help="experiment type")
    parser.add_argument("--is_training", type=int, default=1, choices=[0, 1],
                        help="1 = train then test, 0 = test an existing checkpoint")
    parser.add_argument("--model_id", default="run", help="prefix of the setting name")
    parser.add_argument("--model", default="DLinear", help="model name, e.g. DLinear, TSMixer")

    # data
    parser.add_argument("--data_path", required=True,
                        help="path to a .npz window archive or a long CSV")
    parser.add_argument("--feature_cols", nargs="+", default=["x", "y", "z"],
                        help="feature columns for CSV input")
    parser.add_argument("--id_col", default="track_id", help="track identifier column")
    parser.add_argument("--time_col", default="time",
                        help="timestamp column used for sorting; pass '' to disable")
    parser.add_argument("--split_ratios", nargs=3, type=float, default=[0.7, 0.15, 0.15],
                        metavar=("TRAIN", "VAL", "TEST"),
                        help="track-level split ratios, must sum to 1")
    parser.add_argument("--stride", type=int, default=1, help="window stride for CSV input")
    parser.add_argument("--min_track_len", type=int, default=None,
                        help="drop tracks shorter than this before windowing")

    # window
    parser.add_argument("--seq_len", type=int, default=96, help="encoder length")
    parser.add_argument("--label_len", type=int, default=0,
                        help="accepted for Time-Series-Library compatibility; unused")
    parser.add_argument("--pred_len", type=int, default=96, help="forecast horizon")

    # optimisation
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--learning_rate", type=float, default=1e-3)
    parser.add_argument("--train_epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=5, help="early-stopping patience")
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--d_model", type=int, default=64, help="MLP width for TSMixer")
    parser.add_argument("--e_layers", type=int, default=2, help="number of blocks")
    parser.add_argument("--moving_avg", type=int, default=3, help="DLinear trend kernel")

    # runtime
    parser.add_argument("--seed", type=int, default=2021)
    parser.add_argument("--output_dir", default="./output",
                        help="root for checkpoints/ and results/")
    parser.add_argument("--no_cuda", action="store_true", help="force CPU")
    parser.add_argument("--verbose", action="store_true", help="print every epoch")
    return parser


def setting_name(args) -> str:
    return (f"{args.model_id}_{args.model}_sl{args.seq_len}_pl{args.pred_len}"
            f"_bs{args.batch_size}_lr{args.learning_rate:g}_seed{args.seed}")


def main() -> int:
    args = build_parser().parse_args()
    args.setting = setting_name(args)
    set_seed(args.seed)

    experiment = Exp_Forecast(args)
    print(f"device: {experiment.device}")
    try:
        if args.is_training:
            experiment.train()
        else:
            experiment.test()
    except (FileNotFoundError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
