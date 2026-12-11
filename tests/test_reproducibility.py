"""Guard the observed probability-roundoff regression at a selected cutoff."""

import numpy as np

from src.prediction import predict_cycles
from src.preprocessing import chronological_split


def test_defect_cutoff_is_reproducible_for_single_and_batch(historical_data, trained_bundle):
    _, validation, _ = chronological_split(historical_data)
    batch = predict_cycles(validation, trained_bundle)
    probabilities = batch["defect_probability"].to_numpy()
    threshold = trained_bundle["thresholds"]["defect"]

    # F1 selection uses an observed validation probability. A last-bit change
    # at this exact cutoff previously toggled a cycle's binary prediction.
    boundary_position = int(np.argmin(np.abs(probabilities - threshold)))
    assert probabilities[boundary_position] == threshold
    single = predict_cycles(validation.iloc[[boundary_position]], trained_bundle)
    assert single["defect_probability"].iloc[0] == probabilities[boundary_position]
    assert single["defect_prediction"].iloc[0] == batch["defect_prediction"].iloc[boundary_position]
    assert single["defect_prediction"].iloc[0] == 1

    for _ in range(3):
        repeated = predict_cycles(validation, trained_bundle)
        np.testing.assert_array_equal(probabilities, repeated["defect_probability"].to_numpy())
        np.testing.assert_array_equal(batch["defect_prediction"], repeated["defect_prediction"])
