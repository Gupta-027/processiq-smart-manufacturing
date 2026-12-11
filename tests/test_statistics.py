"""Check mathematical edge cases rather than copying implementation logic."""
import numpy as np
import pandas as pd
import pytest

from config import SENSOR_COLUMNS
from src.contribution_analysis import sensor_contributions, pca_feature_contributions
from src.statistical_analysis import build_normal_profile, z_scores


def test_z_score_known_values_and_zero_standard_deviation():
    normal = pd.DataFrame({name: [10.0, 12.0, 14.0] for name in SENSOR_COLUMNS})
    profile = build_normal_profile(normal)
    observed = pd.DataFrame({name: [16.0] for name in SENSOR_COLUMNS})
    assert np.allclose(z_scores(observed, profile).to_numpy(), 2.0)
    constant = normal.assign(**{SENSOR_COLUMNS[0]: 5.0})
    constant_profile = build_normal_profile(constant)
    equal = observed.assign(**{SENSOR_COLUMNS[0]: 5.0})
    assert z_scores(equal, constant_profile).iloc[0, 0] == 0
    changed = z_scores(observed, constant_profile).iloc[0, 0]
    assert np.isfinite(changed) and changed > 3


def test_sensor_shares_normalize_and_exact_reference_has_zero_shares(historical_data):
    profile = build_normal_profile(historical_data.loc[historical_data.is_anomaly == 0])
    reference = profile["mean"].copy()
    zero = sensor_contributions(reference, profile)
    assert zero.contribution_pct.sum() == pytest.approx(0.0)
    shifted = reference.copy()
    shifted.loc[SENSOR_COLUMNS[0]] += 2 * profile.loc[SENSOR_COLUMNS[0], "std"]
    shifted.loc[SENSOR_COLUMNS[1]] -= profile.loc[SENSOR_COLUMNS[1], "std"]
    shares = sensor_contributions(shifted, profile)
    assert shares.contribution_pct.sum() == pytest.approx(100.0)
    by_name = shares.set_index("parameter")
    assert by_name.loc[SENSOR_COLUMNS[0], "contribution_pct"] == pytest.approx(80.0)
    assert by_name.loc[SENSOR_COLUMNS[1], "contribution_pct"] == pytest.approx(20.0)


def test_missing_sensor_has_no_measured_contribution(historical_data):
    profile = build_normal_profile(historical_data.loc[historical_data.is_anomaly == 0])
    row = profile["mean"].copy()
    row.loc[SENSOR_COLUMNS[0]] = np.nan
    table = sensor_contributions(row, profile).set_index("parameter")
    assert table.loc[SENSOR_COLUMNS[0], "contribution_pct"] == 0
    assert pd.isna(table.loc[SENSOR_COLUMNS[0], "z_score"])


def test_pca_feature_shares_identify_reconstruction_error():
    contributions = pca_feature_contributions(
        np.array([[1., 2., 0.]]), np.array([[0., 0., 0.]]), ["a", "b", "c"]
    ).set_index("feature")
    assert contributions.contribution_pct.sum() == pytest.approx(100.0)
    assert contributions.loc["b", "contribution_pct"] == pytest.approx(80.0)
    no_error = pca_feature_contributions(np.zeros((1, 3)), np.zeros((1, 3)), ["a", "b", "c"])
    assert no_error.contribution_pct.sum() == pytest.approx(0.0)
