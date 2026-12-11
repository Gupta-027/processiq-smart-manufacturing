"""One inference path for historical, manual and uploaded production cycles."""

import numpy as np

from config import SENSOR_COLUMNS
from src.anomaly_detection import isolation_scores, pca_errors, pca_reconstruction
from src.defect_prediction import defect_probabilities
from src.preprocessing import validate_prediction_input
from src.statistical_analysis import statistical_scores, z_scores


def pca_diagnostics(data, bundle):
    validated = validate_prediction_input(data)
    return pca_reconstruction(bundle["pca_pipeline"], validated)


def predict_cycles(data, bundle):
    """Preserve input values and append predictions without fitting anything.

    Z-score contributions describe distance from the normal reference, not the
    internal decision logic of Isolation Forest. Missing readings remain missing
    in the returned data and are median-imputed within each saved ML pipeline.
    """
    validated = validate_prediction_input(data)
    output = validated.copy()
    thresholds = bundle["thresholds"]
    anomaly = isolation_scores(bundle["isolation_pipeline"], validated)
    defect = defect_probabilities(bundle["defect_pipeline"], validated)
    pca = pca_errors(bundle["pca_pipeline"], validated)
    z = statistical_scores(validated, bundle["profile"]).to_numpy()
    contributions = z_scores(validated, bundle["profile"])[SENSOR_COLUMNS].abs()
    output["anomaly_prediction"] = (anomaly >= thresholds["isolation_forest"]).astype(int)
    output["anomaly_score"] = anomaly
    output["defect_prediction"] = (defect >= thresholds["defect"]).astype(int)
    output["defect_probability"] = defect
    output["top_contributing_parameter"] = contributions.idxmax(axis=1)
    output["z_score"] = z
    output["z_prediction"] = (z >= thresholds["z_score"]).astype(int)
    output["pca_error"] = pca
    output["pca_prediction"] = (pca >= thresholds["pca"]).astype(int)
    return output
