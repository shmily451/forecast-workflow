"""Smoke tests for the forecasting workflow."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data_provider.data_loader import load_windows, split_masks  # noqa: E402
from utils.metrics import compute_all, per_horizon_mae  # noqa: E402


@pytest.fixture()
def raw_csv(tmp_path: Path) -> Path:
    path = tmp_path / "raw.csv"
    rows = ["track_id,time,x,y,z"]
    for track in range(8):
        for step in range(40):
            rows.append(f"{track},{step},{step + track},{step * 2},{step * 3}")
    path.write_text("\n".join(rows) + "\n")
    return path


def test_load_windows_counts(raw_csv: Path) -> None:
    features, targets, track_ids, stats = load_windows(
        raw_csv, feature_cols=["x", "y", "z"], seq_len=9, pred_len=15, stride=4)
    # 40 points, window 24, stride 4 -> starts 0,4,8,12,16 -> 5 windows per track.
    assert features.shape == (40, 9, 3)
    assert targets.shape == (40, 15, 3)
    assert stats["tracks_used"] == 8


def test_split_masks_never_overlap(raw_csv: Path) -> None:
    _, _, track_ids, _ = load_windows(
        raw_csv, feature_cols=["x", "y", "z"], seq_len=9, pred_len=15, stride=4)
    masks = split_masks(track_ids, (0.7, 0.15, 0.15), seed=2021)
    train, val, test = masks["train"], masks["val"], masks["test"]
    assert not (train & val).any() and not (val & test).any() and not (train & test).any()
    assert train.any() and val.any() and test.any()


def test_split_masks_rejects_single_track() -> None:
    with pytest.raises(ValueError, match="at least 3 tracks"):
        split_masks(np.zeros(10, dtype=np.int64))


def test_metrics_are_exact() -> None:
    pred = np.zeros((2, 3, 3))
    true = np.ones((2, 3, 3))
    metrics = compute_all(pred, true)
    assert metrics["mae"] == pytest.approx(1.0)
    assert metrics["mse"] == pytest.approx(1.0)
    assert metrics["rmse"] == pytest.approx(1.0)


def test_per_horizon_shape() -> None:
    pred = np.zeros((4, 5, 3))
    true = np.ones((4, 5, 3))
    assert len(per_horizon_mae(pred, true)) == 5


def test_preprocess_writes_npz(raw_csv: Path, tmp_path: Path) -> None:
    output = tmp_path / "windows.npz"
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "preprocess.py"),
         "--input", str(raw_csv), "--output", str(output),
         "--feature_cols", "x", "y", "z",
         "--seq_len", "9", "--pred_len", "15", "--stride", "4"],
        capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    data = np.load(output)
    assert data["X"].shape == (40, 9, 3)


def test_preprocess_rejects_missing_column(raw_csv: Path, tmp_path: Path) -> None:
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "preprocess.py"),
         "--input", str(raw_csv), "--output", str(tmp_path / "w.npz"),
         "--feature_cols", "x", "missing"],
        capture_output=True, text=True, check=False)
    assert result.returncode != 0
    assert "missing columns" in result.stderr


def test_run_py_trains_and_writes_artifacts(tmp_path: Path) -> None:
    """One tiny end-to-end run: data -> train -> results."""
    csv_path = tmp_path / "raw.csv"
    rows = ["track_id,time,x,y,z"]
    for track in range(12):
        for step in range(40):
            rows.append(f"{track},{step},{step + track},{step * 2},{step * 3}")
    csv_path.write_text("\n".join(rows) + "\n")

    result = subprocess.run(
        [sys.executable, "-u", str(ROOT / "run.py"),
         "--model", "DLinear", "--data_path", str(csv_path),
         "--seq_len", "9", "--pred_len", "15", "--stride", "4",
         "--batch_size", "16", "--train_epochs", "2", "--patience", "1",
         "--output_dir", str(tmp_path / "output"), "--no_cuda"],
        capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr + result.stdout

    results = list((tmp_path / "output" / "results").glob("*/metrics.json"))
    assert len(results) == 1
    metrics = json.loads(results[0].read_text())
    assert {"mae", "mse", "rmse"} <= metrics.keys()
    assert (results[0].parent / "pred.npy").is_file()
    assert (results[0].parent / "true.npy").is_file()


def test_report_picks_best_model(tmp_path: Path) -> None:
    for name, value in (("run_Alpha_sl9", 10.0), ("run_Beta_sl9", 7.5)):
        directory = tmp_path / name
        directory.mkdir()
        (directory / "metrics.json").write_text(json.dumps({"mae": value, "mse": 100.0}))

    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "report.py"),
         "--results_dir", str(tmp_path), "--models", "Alpha,Beta"],
        capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    assert "Best MAE" in result.stdout
    assert "Beta" in result.stdout.split("Best MAE")[1]


def test_report_marks_missing_model(tmp_path: Path) -> None:
    directory = tmp_path / "run_Alpha_sl9"
    directory.mkdir()
    (directory / "metrics.json").write_text('{"mae": 1.0}')
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "report.py"),
         "--results_dir", str(tmp_path), "--models", "Alpha,Ghost"],
        capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    assert "Missing runs: Ghost" in result.stdout


@pytest.mark.parametrize("script", ["scripts/compare.sh", "examples/run_demo.sh"])
def test_shell_syntax(script: str) -> None:
    result = subprocess.run(["bash", "-n", str(ROOT / script)],
                            capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
