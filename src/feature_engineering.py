"""Deterministic, target-free sensor features used inside fitted pipelines."""

import numpy as np
import pandas as pd

from config import SENSOR_COLUMNS

FEATURE_COLUMNS = SENSOR_COLUMNS + ["energy_per_cycle_kwh", "cooling_fraction", "pressure_power_ratio"]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Select only sensors and derive three interpretable physical ratios.

    Undefined ratios become NaN and use the training-fitted median imputer.
    Feature engineering is deterministic and learns no statistics. Identifiers,
    machine names, timestamps and all labels are deliberately excluded.
    """
    missing = [column for column in SENSOR_COLUMNS if column not in df]
    if missing:
        raise ValueError("Missing required sensor columns: " + ", ".join(missing))
    features = df[SENSOR_COLUMNS].astype(float).copy()
    features["energy_per_cycle_kwh"] = features["power_consumption_kw"] * features["cycle_duration_sec"] / 3600
    features["cooling_fraction"] = features["cooling_time_sec"] / features["cycle_duration_sec"].replace(0, np.nan)
    features["pressure_power_ratio"] = features["injection_pressure_mpa"] / features["power_consumption_kw"].replace(0, np.nan)
    return features.replace([np.inf, -np.inf], np.nan)[FEATURE_COLUMNS]
