#!/usr/bin/env bash
# Train and evaluate several models sequentially, then aggregate a report.
#
# Usage: bash scripts/compare.sh <data_path> "m1,m2" [extra run.py args...]
#
# A failing model does not abort the sweep; the summary lists what succeeded.
set -uo pipefail

if [[ $# -lt 2 ]]; then
  echo "usage: bash scripts/compare.sh <data_path> \"m1,m2\" [extra args...]" >&2
  exit 64
fi

DATA_PATH=$1
MODELS=$2
shift 2
EXTRA_ARGS=("$@")

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT" || exit 2

PYTHON_BIN=${PYTHON_BIN:-$(command -v python3 || command -v python || true)}
if [[ -z "$PYTHON_BIN" ]]; then
  echo "error: no python interpreter found; set PYTHON_BIN explicitly" >&2
  exit 2
fi

IFS=',' read -r -a MODEL_LIST <<< "$MODELS"
OUTPUT_DIR=${OUTPUT_DIR:-./output}

echo "data:    $DATA_PATH"
echo "models:  ${MODEL_LIST[*]}"
echo "output:  $OUTPUT_DIR"
echo ""

DONE=()
FAILED=()

for MODEL in "${MODEL_LIST[@]}"; do
  MODEL=$(echo "$MODEL" | xargs)
  [[ -z "$MODEL" ]] && continue

  echo "--- $MODEL ---"
  if "$PYTHON_BIN" -u run.py \
      --task_name long_term_forecast --is_training 1 \
      --model "$MODEL" --data_path "$DATA_PATH" --output_dir "$OUTPUT_DIR" \
      "${EXTRA_ARGS[@]}"; then
    DONE+=("$MODEL")
  else
    echo "failed: $MODEL" >&2
    FAILED+=("$MODEL")
  fi
  echo ""
done

echo "================ summary ================"
echo "succeeded: ${#DONE[@]}/${#MODEL_LIST[@]}"
[[ ${#FAILED[@]} -gt 0 ]] && echo "failed:    ${FAILED[*]}"
if [[ ${#DONE[@]} -gt 0 ]]; then
  "$PYTHON_BIN" scripts/report.py \
    --results_dir "$OUTPUT_DIR/results" \
    --models "$(IFS=,; echo "${DONE[*]}")" \
    --output "$OUTPUT_DIR/comparison.md"
fi
echo "========================================="

[[ ${#FAILED[@]} -eq 0 ]]
