"""Check the simulator and raw-data boundaries before model fitting."""
from io import StringIO

import numpy as np
import pandas as pd
import pytest

from config import SENSOR_COLUMNS
from generate_data import generate_dataset
from src.feature_engineering import build_features
from src.preprocessing import (
    chronological_split,
    validate_dataset,
    validate_prediction_input,
)


def test_generation_is_seeded_and_contains_separate_targets(historical_data):
    pd.testing.assert_frame_equal(
        historical_data, generate_dataset(n_cycles=1800, seed=42)
    )
    assert len(historical_data) == 1800
    assert historical_data["cycle_id"].is_unique
    assert historical_data["is_anomaly"].mean() == pytest.approx(0.10)
    assert historical_data["anomaly_type"].nunique() == 8  # normal + seven mechanisms
    assert set(historical_data["is_defective"].unique()) <= {0, 1}
    assert ((historical_data.is_anomaly == 1) & (historical_data.is_defective == 0)).any()
    assert ((historical_data.is_anomaly == 0) & (historical_data.is_defective == 1)).any()
    missing_rate = historical_data[SENSOR_COLUMNS].isna().to_numpy().mean()
    assert 0 < missing_rate < 0.02


def test_cleaning_preserves_anomalies_and_refuses_duplicates(historical_data):
    clean = validate_dataset(historical_data)
    assert len(clean) == len(historical_data)
    assert clean.is_anomaly.sum() == historical_data.is_anomaly.sum()
    duplicated = pd.concat([historical_data, historical_data.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError):
        validate_dataset(duplicated)


def test_chronological_partition_has_no_overlap(historical_data):
    train, validation, test = chronological_split(historical_data.sample(frac=1, random_state=5))
    assert [len(x) for x in (train, validation, test)] == [1260, 270, 270]
    assert pd.to_datetime(train.timestamp).max() < pd.to_datetime(validation.timestamp).min()
    assert pd.to_datetime(validation.timestamp).max() < pd.to_datetime(test.timestamp).min()
    assert set(train.cycle_id).isdisjoint(validation.cycle_id)
    assert set(train.cycle_id).isdisjoint(test.cycle_id)
    assert set(validation.cycle_id).isdisjoint(test.cycle_id)


def test_feature_allowlist_prevents_target_leakage(historical_data):
    features = build_features(historical_data)
    forbidden = {"cycle_id", "timestamp", "machine_id", "anomaly_type", "is_anomaly", "is_defective"}
    assert not forbidden.intersection(features.columns)
    assert set(SENSOR_COLUMNS).issubset(features.columns)
    changed = historical_data.assign(
        is_anomaly=1-historical_data.is_anomaly,
        is_defective=1-historical_data.is_defective,
        anomaly_type="arbitrary label",
        cycle_id="arbitrary identifier",
        machine_id="arbitrary machine",
        timestamp="1900-01-01",
    )
    pd.testing.assert_frame_equal(features, build_features(changed))


def test_prediction_validation_accepts_partial_missing(historical_data):
    sample = historical_data[SENSOR_COLUMNS].iloc[:2].copy()
    sample.loc[sample.index[0], SENSOR_COLUMNS[0]] = np.nan
    validated = validate_prediction_input(sample)
    assert pd.isna(validated.loc[sample.index[0], SENSOR_COLUMNS[0]])
    assert len(validated) == 2


@pytest.mark.parametrize("problem", ["missing_column", "text", "infinity", "all_missing", "negative", "empty"])
def test_invalid_batch_input_is_rejected(historical_data, problem):
    sample = historical_data[SENSOR_COLUMNS].iloc[:2].copy()
    if problem == "missing_column":
        sample = sample.drop(columns=SENSOR_COLUMNS[0])
    elif problem == "text":
        sample[SENSOR_COLUMNS[0]] = "broken sensor"
    elif problem == "infinity":
        sample.loc[sample.index[0], SENSOR_COLUMNS[0]] = np.inf
    elif problem == "all_missing":
        sample.loc[sample.index[0], SENSOR_COLUMNS] = np.nan
    elif problem == "negative":
        sample.loc[sample.index[0], SENSOR_COLUMNS[0]] = -999.0
    elif problem == "empty":
        sample = sample.iloc[:0]
    # Round-trip through actual CSV parsing, as for a user upload.
    parsed = pd.read_csv(StringIO(sample.to_csv(index=False)))
    with pytest.raises(ValueError):
        validate_prediction_input(parsed)


def test_malformed_csv_cannot_enter_prediction_validation():
    with pytest.raises((pd.errors.ParserError, ValueError)):
        frame = pd.read_csv(StringIO('temperature_c,injection_pressure_mpa\n"unterminated,85\n'))
        validate_prediction_input(frame)
