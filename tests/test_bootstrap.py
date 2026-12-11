"""Check first-run setup and recovery without touching the project artifacts."""
import json

import pandas as pd
import pytest

import train
from generate_data import generate_dataset


def test_bootstrap_generates_once_and_restores_reports_without_retraining(tmp_path, monkeypatch):
    data_path = tmp_path / "data" / "manufacturing_data.csv"
    sample_path = tmp_path / "data" / "sample_prediction.csv"
    model_path = tmp_path / "models" / "processiq.joblib"
    reports_path = tmp_path / "reports"
    for name, value in (
        ("DATA_PATH", data_path),
        ("SAMPLE_PATH", sample_path),
        ("MODEL_PATH", model_path),
        ("REPORTS_DIR", reports_path),
    ):
        monkeypatch.setattr(train, name, value)

    generation_calls = []

    def small_simulation():
        generation_calls.append(True)
        return generate_dataset(n_cycles=1800, seed=42)

    monkeypatch.setattr(train, "generate_dataset", small_simulation)
    assert not data_path.exists() and not model_path.exists()
    first = train.ensure_artifacts()
    assert generation_calls == [True]
    assert first["metadata"]["n_rows"] == 1800
    assert len(pd.read_csv(data_path)) == 1800
    assert model_path.exists()
    assert sample_path.exists()
    assert {"is_anomaly", "is_defective", "anomaly_type"}.isdisjoint(pd.read_csv(sample_path).columns)
    report_files = [reports_path / name for name in (
        "evaluation.json", "model_comparison.csv", "test_predictions.csv"
    )]
    assert all(path.exists() for path in report_files)
    model_stamp = model_path.stat().st_mtime_ns
    data_stamp = data_path.stat().st_mtime_ns

    def unexpected_training(*args, **kwargs):
        pytest.fail("Existing valid models must be loaded without retraining.")

    monkeypatch.setattr(train, "train_models", unexpected_training)
    reused = train.ensure_artifacts()
    assert reused["metadata"] == first["metadata"]
    assert model_path.stat().st_mtime_ns == model_stamp
    assert data_path.stat().st_mtime_ns == data_stamp
    assert generation_calls == [True]

    # Reports can be reconstructed entirely from the stored evaluation artifact.
    for path in report_files:
        path.unlink()
    recovered = train.ensure_artifacts()
    assert all(path.exists() for path in report_files)
    saved = json.loads(report_files[0].read_text(encoding="utf-8"))
    assert saved["metadata"] == first["metadata"]
    assert saved["metrics"] == first["metrics"]
    assert recovered["thresholds"] == first["thresholds"]
    assert model_path.stat().st_mtime_ns == model_stamp
    assert data_path.stat().st_mtime_ns == data_stamp
    assert generation_calls == [True]

    # A malformed report also gets repaired from the model, without a new fit.
    report_files[0].write_text("{broken JSON", encoding="utf-8")
    train.ensure_artifacts()
    assert json.loads(report_files[0].read_text(encoding="utf-8"))["metadata"] == first["metadata"]
    assert model_path.stat().st_mtime_ns == model_stamp
