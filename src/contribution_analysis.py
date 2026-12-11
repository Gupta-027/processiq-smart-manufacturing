"""Statistical investigation priorities, never causal or exact model explanations."""

import numpy as np
import pandas as pd

from config import SENSOR_COLUMNS
from src.statistical_analysis import z_scores

SUGGESTIONS = {
    "temperature_c": "Review temperature sensor readings and heater settings.",
    "injection_pressure_mpa": "Inspect pressure measurement history and injection settings.",
    "cooling_time_sec": "Review cooling timer settings and coolant availability.",
    "vibration_mm_s": "Review machine vibration trends and inspect mechanical alignment.",
    "power_consumption_kw": "Investigate changes in power consumption and electrical load.",
    "cycle_duration_sec": "Review cycle timing and production interruptions.",
    "rotational_speed_rpm": "Review screw rotational speed and drive settings.",
    "material_moisture_pct": "Review material drying conditions and moisture measurements.",
}


def sensor_contributions(row: pd.Series | dict, profile: pd.DataFrame, threshold: float = 3.0) -> pd.DataFrame:
    """Rank each sensor's squared-Z share; observed zero deviations total 0%.

    Shares indicate statistical deviations and investigation priorities. They
    do not establish causation or exactly explain Isolation Forest decisions.
    Missing sensor contributions are excluded (0%) and explicitly labelled.
    """
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("The Z-score threshold must be positive and finite.")
    values = pd.Series(row).reindex(SENSOR_COLUMNS).astype(float)
    scores = z_scores(values.to_frame().T, profile).iloc[0]
    squares = scores.fillna(0).pow(2)
    total = squares.sum()
    reference = profile.loc[SENSOR_COLUMNS, "mean"]
    difference = values - reference
    denominator = reference.abs().replace(0, np.nan)
    result = pd.DataFrame({
        "parameter": SENSOR_COLUMNS,
        "actual_value": values.to_numpy(),
        "reference_mean": reference.to_numpy(),
        "z_score": scores.to_numpy(),
        "contribution_pct": (squares / total * 100 if total > 0 else squares * 0).to_numpy(),
        "direction": ["Missing" if pd.isna(value) else "Above reference" if value > 1e-12 else "Below reference" if value < -1e-12 else "At reference" for value in difference],
        "suggested_inspection": [SUGGESTIONS[sensor] for sensor in SENSOR_COLUMNS],
        "deviation_pct": (difference / denominator * 100).to_numpy(),
        "status": ["Missing" if pd.isna(score) else "Warning" if abs(score) >= threshold else "Normal" for score in scores],
    })
    return result.sort_values("contribution_pct", ascending=False, kind="stable").reset_index(drop=True)


def pca_feature_contributions(original_scaled, reconstructed, feature_names) -> pd.DataFrame:
    """Return squared residuals and percentage shares for one PCA observation."""
    original = np.asarray(original_scaled, dtype=float).reshape(-1)
    restored = np.asarray(reconstructed, dtype=float).reshape(-1)
    if len(original) != len(restored) or len(original) != len(feature_names):
        raise ValueError("PCA observations and feature names must have equal lengths.")
    residuals = np.square(original - restored)
    total = residuals.sum()
    shares = residuals / total * 100 if total > 0 else np.zeros_like(residuals)
    return pd.DataFrame({"feature": feature_names, "squared_error": residuals, "contribution_pct": shares}).sort_values("squared_error", ascending=False, kind="stable").reset_index(drop=True)
