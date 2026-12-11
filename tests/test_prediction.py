"""Integration checks for fitted transforms, inference and persisted models."""
import joblib
import numpy as np
import pandas as pd

from config import SENSOR_COLUMNS
from src.feature_engineering import build_features
from src.prediction import predict_cycles
from src.preprocessing import chronological_split


def test_imputer_and_scaler_fit_only_training_partition(historical_data, trained_bundle):
    training, _, _ = chronological_split(historical_data)
    for key, subset in (
        ("isolation_pipeline", training),
        ("defect_pipeline", training),
        ("pca_pipeline", training.loc[training.is_anomaly == 0]),
    ):
        pipeline = trained_bundle[key]
        features = build_features(subset)
        expected_medians = features.median().to_numpy()
        np.testing.assert_allclose(pipeline.named_steps["imputer"].statistics_, expected_medians)
        imputed = pipeline.named_steps["imputer"].transform(features)
        np.testing.assert_allclose(pipeline.named_steps["scaler"].mean_, imputed.mean(axis=0))
        assert int(pipeline.named_steps["scaler"].n_samples_seen_) == len(subset)


def test_single_and_batch_prediction_agree(historical_data, trained_bundle):
    inputs = historical_data.iloc[-5:][SENSOR_COLUMNS].copy()
    batch = predict_cycles(inputs, trained_bundle)
    singles = pd.concat([predict_cycles(inputs.iloc[[i]], trained_bundle) for i in range(len(inputs))])
    pd.testing.assert_frame_equal(batch, singles)
    assert batch.anomaly_prediction.isin([0, 1, False, True]).all()
    assert batch.defect_prediction.isin([0, 1, False, True]).all()
    assert batch.defect_probability.between(0, 1).all()
    assert np.isfinite(batch.anomaly_score).all()
    assert batch.top_contributing_parameter.isin(SENSOR_COLUMNS).all()


def test_missing_reading_is_imputed_for_prediction(historical_data, trained_bundle):
    sample = historical_data.iloc[-1:][SENSOR_COLUMNS].copy()
    sample.loc[sample.index[0], SENSOR_COLUMNS[0]] = np.nan
    predictions = predict_cycles(sample, trained_bundle)
    assert np.isfinite(predictions.anomaly_score.iloc[0])
    assert np.isfinite(predictions.defect_probability.iloc[0])
    assert pd.isna(predictions[SENSOR_COLUMNS[0]].iloc[0])  # preserve the original observation


def test_prediction_ignores_targets_and_metadata(historical_data, trained_bundle):
    sample = historical_data.iloc[-4:].copy()
    original = predict_cycles(sample, trained_bundle)
    poisoned = sample.assign(is_anomaly=999, is_defective=999, anomaly_type="noise", machine_id="other")
    changed = predict_cycles(poisoned, trained_bundle)
    result_columns = ["anomaly_prediction", "anomaly_score", "defect_probability", "defect_prediction", "pca_error", "z_score"]
    pd.testing.assert_frame_equal(original[result_columns], changed[result_columns])


def test_model_save_load_preserves_outputs(tmp_path, historical_data, trained_bundle):
    artifact_path = tmp_path / "model.joblib"
    joblib.dump(trained_bundle, artifact_path)
    loaded = joblib.load(artifact_path)
    inputs = historical_data.iloc[-3:][SENSOR_COLUMNS]
    pd.testing.assert_frame_equal(predict_cycles(inputs, trained_bundle), predict_cycles(inputs, loaded))
    assert loaded["thresholds"] == trained_bundle["thresholds"]


def test_reported_metrics_are_calculated_from_test_predictions(trained_bundle):
    from sklearn.metrics import confusion_matrix, f1_score
    test = trained_bundle["test_predictions"]
    for name, target, prediction in (
        ("isolation_forest", "is_anomaly", "anomaly_prediction"),
        ("random_forest", "is_defective", "defect_prediction"),
    ):
        metrics = trained_bundle["metrics"][name]
        assert metrics["confusion_matrix"] == confusion_matrix(test[target], test[prediction], labels=[0, 1]).tolist()
        assert np.isclose(metrics["f1"], f1_score(test[target], test[prediction], zero_division=0))
