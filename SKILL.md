---
name: forecast-workflow
description: Runs time-series forecasting experiments end to end — builds sliding-window datasets from track-level CSV, trains and evaluates models, sweeps several baselines under one protocol, and aggregates a Markdown report. Use when asked to train or evaluate a forecasting model, compare baselines on identical data splits, convert trajectory or sensor logs into seq_len/pred_len windows, or summarise finished experiment metrics.
license: MIT
compatibility: Requires Python 3.9+ with numpy, pandas and PyTorch. CPU is enough for the demo; a CUDA device is used automatically when available.
metadata:
  author: shmily451
  version: "3.0.0"
allowed-tools: Bash(python:*) Bash(bash:*) Read Write Glob Grep
---

# Forecast Workflow

A working forecasting project — not a set of shell wrappers. It follows the
structure of [Time-Series-Library](https://github.com/thuml/Time-Series-Library):
one `run.py` entry, data loading in `data_provider/`, the loop in `exp/`, models in
`models/`, shared helpers in `utils/`.

## Quick start

```bash
# 1. inspect the full option surface
python run.py --help

# 2. long CSV -> sliding windows (.npz that run.py also accepts directly)
python scripts/preprocess.py --input raw.csv --output data/demo.npz \
    --feature_cols x y z --seq_len 9 --pred_len 15 --stride 4

# 3. train + test one model
python run.py --task_name long_term_forecast --is_training 1 \
    --model DLinear --data_path data/demo.npz \
    --seq_len 9 --label_len 0 --pred_len 15 \
    --batch_size 64 --learning_rate 1e-3 --train_epochs 30

# 4. evaluate an existing checkpoint
python run.py --task_name long_term_forecast --is_training 0 \
    --model DLinear --data_path data/demo.npz --seq_len 9 --pred_len 15

# 5. sweep baselines, then aggregate
bash scripts/compare.sh data/demo.npz "DLinear,TSMixer" --seq_len 9 --pred_len 15
```

`run.py --data_path` accepts either a `.npz` produced by `preprocess.py` or a raw
long-format CSV, so step 2 is optional.

## Module map

| Path | Responsibility |
|---|---|
| `run.py` | Argument parsing, setting name, dispatch to train or test |
| `data_provider/data_loader.py` | Window extraction and the PyTorch `Dataset` |
| `data_provider/data_factory.py` | Track-level splits, cached, plus `DataLoader`s |
| `exp/exp_forecast.py` | Epoch loop, early stopping, artefact writing |
| `models/` | `MODEL_REGISTRY` and the reference models |
| `utils/metrics.py` | MAE/MSE/RMSE/MAPE/MSPE/ADE/FDE |
| `utils/tools.py` | Seeding, cosine LR, early stopping, parameter count |
| `scripts/` | `preprocess.py`, `report.py`, `compare.sh` |

## Outputs

Every run writes one setting directory, named
`{model_id}_{model}_sl{seq_len}_pl{pred_len}_bs{batch}_lr{lr}_seed{seed}`:

```
output/checkpoints/<setting>/checkpoint.pth     # best validation epoch
output/results/<setting>/metrics.json          # all metrics, original scale
output/results/<setting>/pred.npy, true.npy    # for post-hoc analysis
output/results/<setting>/summary.json          # hyperparameters + runtime
output/comparison.md                            # produced by compare.sh
```

## Invariants that keep a comparison honest

1. **Split by track, never by window.** Consecutive windows overlap, so a
   window-level split leaks the target across splits. `split_masks` partitions
   track ids and guarantees no track appears in two splits.
2. **One protocol per sweep.** Keep `seq_len`, `pred_len`, `stride`, `batch_size`,
   dropout and seed identical across models; only `--model` changes.
3. **Metrics on the original scale.** Report the physical unit, not normalised
   values.
4. **Same model-selection rule.** Every model picks its checkpoint by validation
   loss with the same patience.

Changing any of these per model invalidates the ranking — record it as a separate
setting instead.

## Using another project's checkpoints

`run.py` is self-contained: no external project layout is assumed. To evaluate a
model that lives elsewhere, register it in `models/__init__.py`, keeping the
`Model(configs)` + `forward(x: [B,L,C]) -> [B,H,C]` contract.

## Failure handling

| Symptom | Cause and fix |
|---|---|
| `split 'val' is empty` | Too few tracks; `split_masks` needs ≥3. Add tracks or pass `--split_ratios`. |
| `no windows produced` | Tracks shorter than `seq_len + pred_len`, or wrong `--feature_cols`. |
| `checkpoint not found` | `--is_training 0` before training, or a different `--output_dir`. |
| Metrics identical across models | Setting-name collision; each run must get its own `--model_id`. |
| CUDA out of memory | Lower `--batch_size`, or add `--no_cuda`. |
| Loss becomes `nan` | Lower `--learning_rate`; check the CSV for non-finite rows (they are reported by `preprocess.py`). |

Deeper references: [metrics](references/metrics.md),
[troubleshooting](references/troubleshooting.md).
