"""Verified-normal training reference profile and transparent Z-score baseline."""

import numpy as np
import pandas as pd

from config import SENSOR_COLUMNS


def build_normal_profile(normal_train: pd.DataFrame) -> pd.DataFrame:
    """Estimate sensor statistics only from historically verified normal cycles.

    The caller must supply training rows whose normal status is known. This
    educational assumption differs from fully unsupervised anomaly detection.
    Bounds are 1st/99th percentiles, not engineering safety limits.
    """
    if normal_train.empty:
        raise ValueError("At least one verified normal training cycle is required.")
    values = normal_train[SENSOR_COLUMNS].astype(float)
    if values.notna().sum().lt(2).any():
        raise ValueError("Each sensor needs at least two observed normal training values.")
    profile = pd.DataFrame({
        "mean": values.mean(), "median": values.median(),
        "std": values.std(ddof=1), "variance": values.var(ddof=1),
        "min": values.min(), "max": values.max(),
        "lower_limit": values.quantile(0.01), "upper_limit": values.quantile(0.99),
        "q1": values.quantile(0.25), "q3": values.quantile(0.75),
    })
    profile["iqr"] = profile["q3"] - profile["q1"]
    profile.index.name = "parameter"
    return profile


def z_scores(df: pd.DataFrame, profile: pd.DataFrame) -> pd.DataFrame:
    """Compute (value - normal mean) / normal sample SD safely.

    For a constant sensor, an unchanged reading gets Z=0 and a changed reading
    receives the signed finite sentinel 1e6. Missing readings remain NaN. The
    sentinel flags violations without infinities in charts or contributions.
    """
    values = df[SENSOR_COLUMNS].astype(float)
    difference = values.subtract(profile.loc[SENSOR_COLUMNS, "mean"], axis="columns")
    std = profile.loc[SENSOR_COLUMNS, "std"]
    scores = difference.divide(std.where(std.abs() > 1e-12, np.nan), axis="columns")
    for sensor in std.index[std.abs().le(1e-12) | std.isna()]:
        scores[sensor] = np.where(difference[sensor].abs().le(1e-12), 0.0, np.sign(difference[sensor]) * 1e6)
        scores.loc[values[sensor].isna(), sensor] = np.nan
    return scores


def statistical_scores(df: pd.DataFrame, profile: pd.DataFrame) -> pd.Series:
    """Return each cycle's maximum absolute sensor Z-score (NaN if all absent)."""
    return z_scores(df, profile).abs().max(axis=1).rename("z_score")
