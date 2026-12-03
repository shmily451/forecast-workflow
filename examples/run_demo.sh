#!/usr/bin/env bash
# End-to-end demo: synthetic data -> train two models -> aggregate report.
# Runs on CPU in well under a minute.
#
# Usage: bash examples/run_demo.sh
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT

PYTHON_BIN=${PYTHON_BIN:-$(command -v python3 || command -v python || true)}
if [[ -z "$PYTHON_BIN" ]]; then
  echo "error: no python interpreter found; set PYTHON_BIN explicitly" >&2
  exit 2
fi

cd "$ROOT" || exit 2

echo "1/4 generate synthetic tracks"
"$PYTHON_BIN" examples/make_demo_data.py --output "$WORK/raw.csv" --tracks 24 --points 64

echo "2/4 build sliding windows"
"$PYTHON_BIN" scripts/preprocess.py \
  --input "$WORK/raw.csv" --output "$WORK/demo.npz" \
  --feature_cols x y z --seq_len 9 --pred_len 15 --stride 4 \
  --report "$WORK/preprocess.json"

echo "3/4 train two models on CPU"
for MODEL in DLinear TSMixer; do
  "$PYTHON_BIN" -u run.py \
    --task_name long_term_forecast --is_training 1 \
    --model "$MODEL" --data_path "$WORK/demo.npz" \
    --seq_len 9 --label_len 0 --pred_len 15 \
    --batch_size 32 --learning_rate 1e-3 --train_epochs 8 --patience 3 \
    --output_dir "$WORK/output" --no_cuda
done

echo "4/4 aggregate report"
"$PYTHON_BIN" scripts/report.py \
  --results_dir "$WORK/output/results" \
  --models "DLinear,TSMixer" --metric MAE

echo "demo finished"
