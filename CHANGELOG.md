# Changelog

All notable changes to this project are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [3.0.0] - 2026-12-03

Renamed from `timeseries-workflow` to `forecast-workflow` and restructured after
[Time-Series-Library](https://github.com/thuml/Time-Series-Library): the scripts are now a runnable
project rather than wrappers around an external `run.py`.

### Added
- `run.py` single entry point with Time-Series-Library-compatible flags (`--task_name`,
  `--is_training`, `--model`, `--data_path`, `--seq_len`, `--label_len`, `--pred_len`, ...).
- `data_provider/data_loader.py` (`WindowDataset`, `load_windows`, `split_masks`) and
  `data_provider/data_factory.py` (`build_splits`, `data_provider`).
- `exp/exp_forecast.py`: epoch loop, cosine LR, early stopping, checkpointing, and
  `metrics.json` / `pred.npy` / `true.npy` / `summary.json` artefacts.
- `models/` with a `MODEL_REGISTRY` plus reference `DLinear` and `TSMixer` implementations.
- `utils/metrics.py` (MAE/MSE/RMSE/MAPE/MSPE/ADE/FDE, per-horizon MAE) and
  `utils/tools.py` (seeding, LR schedule, `EarlyStopping`, parameter count).

### Changed
- Splits are now **track-level**, preventing leakage between overlapping windows.
- `scripts/preprocess.py` reuses the loader's windowing code instead of duplicating it.
- `scripts/compare.sh` runs `run.py` per model and then calls `scripts/report.py`.
- `SKILL.md`, `README.md`, `README.zh-CN.md` and CI updated for the new layout and name.

### Removed
- `scripts/train.sh` and `scripts/evaluate.sh` — superseded by `run.py --is_training 0|1`.

## [2.0.0] - 2026-12-03

### Changed
- `SKILL.md` rewritten to the Agent Skills specification.
- `templates/` renamed to `scripts/`.
- `README.md` rewritten (English) with a Chinese translation added.

### Added
- `LICENSE`, `.gitignore`, `pyproject.toml`, `CONTRIBUTING.md`, `references/`, `examples/`,
  `tests/`, `.github/workflows/ci.yml`.

### Fixed
- `train.sh` / `evaluate.sh` accepted a project directory but never entered it.
- `report.py` could read the same metrics file for every model.
- `compare.sh` aborted or silently continued on failures.

## [1.0.0] - 2026-06-04

### Added
- Initial release: `SKILL.md`, `README.md`, and five templates for preprocessing, training,
  evaluation, comparison, and reporting.
