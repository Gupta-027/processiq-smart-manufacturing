"""Validate raw data and split chronology before any fitted preprocessing."""

import numpy as np
import pandas as pd

from config import METADATA_COLUMNS, SENSOR_COLUMNS, TARGET_COLUMNS


def validate_prediction_input(df: pd.DataFrame) -> pd.DataFrame:
    """Return a validated copy, retaining original metadata and extra columns.

    Missing individual readings are accepted for training-fitted median
    imputation. Missing columns, invalid numeric strings, infinities, negative
    physical readings and rows with no sensor observations are rejected.
    Targets, if supplied, are retained for export but never become features.
    """
    if not isinstance(df, pd.DataFrame):
        raise ValueError("Input must be a pandas DataFrame.")
    if df.empty:
        raise ValueError("Input contains no rows.")
    if not df.columns.is_unique:
        raise ValueError("Input contains duplicate column names.")
    missing = [name for name in SENSOR_COLUMNS if name not in df.columns]
    if missing:
        raise ValueError("Missing required sensor columns: " + ", ".join(missing))
    result = df.copy()
    for name in SENSOR_COLUMNS:
        try:
            numeric = pd.to_numeric(result[name], errors="raise")
        except (ValueError, TypeError) as exc:
            raise ValueError(f"Sensor '{name}' contains invalid numeric values.") from exc
        if numeric.dtype.kind == "b":
            raise ValueError(f"Sensor '{name}' must contain numbers, not boolean values.")
        numeric = numeric.astype(float)
        if np.isinf(numeric.to_numpy()).any():
            raise ValueError(f"Sensor '{name}' contains infinite values.")
        if (numeric < 0).any():
            raise ValueError(f"Sensor '{name}' cannot contain negative readings.")
        result[name] = numeric
    if result[SENSOR_COLUMNS].isna().all(axis=1).any():
        raise ValueError("Each input row must contain at least one observed sensor reading.")
    return result


def validate_dataset(df: pd.DataFrame, require_targets: bool = True) -> pd.DataFrame:
    """Validate without deleting duplicates or removing genuine anomalies."""
    result = validate_prediction_input(df)
    required = METADATA_COLUMNS + (TARGET_COLUMNS if require_targets else [])
    missing = [name for name in required if name not in result.columns]
    if missing:
        raise ValueError("Missing required dataset columns: " + ", ".join(missing))
    if result[METADATA_COLUMNS].isna().any().any():
        raise ValueError("Cycle identifiers, timestamps and machine identifiers cannot be missing.")
    if result.duplicated().any() or result["cycle_id"].duplicated().any():
        raise ValueError("Duplicate production cycles detected; review duplicate cycle_id values.")
    try:
        result["timestamp"] = pd.to_datetime(result["timestamp"], errors="raise")
    except (ValueError, TypeError) as exc:
        raise ValueError("timestamp contains invalid datetime values.") from exc
    if result["timestamp"].isna().any():
        raise ValueError("timestamp cannot be missing.")
    if require_targets:
        for name in ("is_anomaly", "is_defective"):
            numeric = pd.to_numeric(result[name], errors="coerce")
            if numeric.isna().any() or not numeric.isin([0, 1]).all():
                raise ValueError(f"'{name}' must contain only binary labels 0 or 1.")
            result[name] = numeric.astype(int)
        if result["anomaly_type"].isna().any():
            raise ValueError("anomaly_type cannot be missing.")
        expected_normal = result["anomaly_type"].eq("normal")
        if not expected_normal.eq(result["is_anomaly"].eq(0)).all():
            raise ValueError("anomaly_type must agree with is_anomaly labels.")
    return result


def chronological_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split approximately 70/15/15, keeping tied timestamps in one partition.

    No imputer, scaler or model is fitted here. Original indices are preserved
    so callers can join evaluation outputs back to the source cycles.
    """
    if "timestamp" not in df or len(df) < 10:
        raise ValueError("Chronological splitting requires timestamps and at least 10 rows.")
    ordered = df.copy()
    ordered["timestamp"] = pd.to_datetime(ordered["timestamp"], errors="raise")
    if ordered["timestamp"].isna().any():
        raise ValueError("Cannot split missing timestamps.")
    ordered = ordered.sort_values("timestamp", kind="stable")
    timestamps = ordered["timestamp"]
    first = int(timestamps.searchsorted(timestamps.iloc[int(len(df) * 0.70) - 1], side="right"))
    second = int(timestamps.searchsorted(timestamps.iloc[int(len(df) * 0.85) - 1], side="right"))
    if not 0 < first < second < len(ordered):
        raise ValueError("Timestamp groups cannot form three non-empty chronological partitions.")
    return ordered.iloc[:first].copy(), ordered.iloc[first:second].copy(), ordered.iloc[second:].copy()


def missing_value_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Summarise missing readings without fitting or modifying any values."""
    counts = df[SENSOR_COLUMNS].isna().sum()
    return pd.DataFrame({"missing_count": counts, "missing_pct": counts / max(len(df), 1) * 100})
