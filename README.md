# Forecast Workflow

[![CI](https://github.com/shmily451/forecast-workflow/actions/workflows/ci.yml/badge.svg)](https://github.com/shmily451/forecast-workflow/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Agent Skill](https://img.shields.io/badge/agent%20skill-SKILL.md-6b4fbb.svg)](SKILL.md)

English | [简体中文](README.zh-CN.md)

An [Agent Skill](https://agentskills.io/specification) that doubles as a runnable forecasting
project. It follows the architecture of
[Time-Series-Library](https://github.com/thuml/Time-Series-Library): one `run.py` entry,
`data_provider/` for loading, `exp/` for the training loop, `models/` for architectures, `utils/` for
metrics and tooling.

Unlike a wrapper around someone else's `run.py`, everything needed to train, evaluate and compare is
in this repository — the demo runs on CPU in under a minute with no external data.

## Why this exists

Experiment scripts converge on five steps and every re-implementation drifts: different window
sizes, different splits, different metric definitions. Here the five steps are pinned down as
modules with tests, and the invariants that make a multi-model comparison valid are written down and
enforced in code — most importantly, splitting by track rather than by window.

## Install

```bash
# as a project-scoped skill
mkdir -p .opencode/skills
git clone https://github.com/shmily451/forecast-workflow.git \
  .opencode/skills/forecast-workflow

# or as a plain project, then just run it
git clone https://github.com/shmily451/forecast-workflow.git
cd forecast-workflow && python run.py --help
```

Requires Python 3.9+ with `numpy`, `pandas`, `torch`. See
[Quick start](#quick-start) for the demo.

## Quick start

```bash
python run.py --task_name long_term_forecast --is_training 1 \
    --model DLinear --data_path data/demo.npz \
    --seq_len 9 --label_len 0 --pred_len 15 \
    --batch_size 64 --learning_rate 1e-3 --train_epochs 30
```

Zero-dependency end-to-end demo (synthetic data, two models, CPU):

```bash
bash examples/run_demo.sh
```

## Architecture

```
forecast-workflow/
├── run.py                  # single entry point
├── data_provider/
│   ├── data_loader.py      # window extraction + WindowDataset
│   └── data_factory.py     # track-level splits, cached, DataLoaders
├── exp/
│   └── exp_forecast.py     # train / validate / test, artefact writing
├── models/
│   ├── __init__.py         # MODEL_REGISTRY
│   ├── dlinear.py
│   └── tsmixer.py
├── utils/
│   ├── metrics.py          # MAE/MSE/RMSE/MAPE/MSPE/ADE/FDE
│   └── tools.py            # seeding, cosine LR, EarlyStopping
├── scripts/
│   ├── preprocess.py       # CSV -> .npz windows
│   ├── report.py           # run directories -> Markdown
│   └── compare.sh          # sequential multi-model sweep
├── references/             # metrics.md, troubleshooting.md
├── examples/               # synthetic data + one-command demo
└── tests/
```

Each model implements `Model(configs)` with `forward(x: [B, seq_len, C]) -> [B, pred_len, C]`,
matching the Time-Series-Library contract. Register a new one in `models/__init__.py`.

## CLI

The flags mirror Time-Series-Library, so existing command lines transfer directly.

| Flag | Default | Meaning |
|---|---|---|
| `--task_name` | `long_term_forecast` | experiment type |
| `--is_training` | `1` | `1` train then test, `0` test only |
| `--model` | `DLinear` | key in `MODEL_REGISTRY` |
| `--data_path` | required | `.npz` windows or a long CSV |
| `--seq_len` / `--pred_len` | `96` / `96` | window and horizon |
| `--label_len` | `0` | accepted for compatibility, unused |
| `--split_ratios` | `0.7 0.15 0.15` | track-level train/val/test |
| `--batch_size` / `--learning_rate` | `64` / `1e-3` | optimisation |
| `--train_epochs` / `--patience` | `30` / `5` | schedule and early stopping |
| `--output_dir` | `./output` | root for `checkpoints/` and `results/` |

## Outputs

```
output/checkpoints/<setting>/checkpoint.pth     # best validation epoch
output/results/<setting>/metrics.json          # all metrics, original scale
output/results/<setting>/pred.npy, true.npy
output/results/<setting>/summary.json
output/comparison.md                            # written by compare.sh
```

`<setting>` is `{model_id}_{model}_sl{seq_len}_pl{pred_len}_bs{batch}_lr{lr}_seed{seed}`, so runs
never overwrite each other.

## Fair-comparison invariants

- **Split by track, not by window** — overlapping windows would leak the target.
- **One protocol per sweep** — only `--model` changes; window, batch size, dropout and seed stay
  fixed.
- **Metrics on the original scale**, in physical units.
- **Same checkpoint-selection rule** — validation loss, same patience.

See [references/metrics.md](references/metrics.md) for definitions, why window-level and stitched
protocols are not comparable, and how to test whether a gap is real (paired bootstrap).

## Development

```bash
python -m pip install numpy pandas torch pytest ruff
python -m pytest tests -q
ruff check .
bash -n scripts/*.sh examples/*.sh && shellcheck scripts/*.sh examples/*.sh
```

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). `SKILL.md` must keep valid frontmatter for the
[Agent Skills spec](https://agentskills.io/specification) and stay under 500 lines.

## Acknowledgements

The module layout follows [Time-Series-Library](https://github.com/thuml/Time-Series-Library)
(MIT). The reference implementations follow the original papers — DLinear
(Zeng et al., AAAI 2023) and TSMixer (Chen et al., TMLR 2023) — and are written
independently; no upstream source is copied verbatim.

## License

[MIT](LICENSE)
