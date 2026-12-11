"""Train on the first 70%, choose thresholds on 15%, evaluate the final 15%."""

from datetime import datetime, timezone
import hashlib
import json

import joblib
import numpy as np
import pandas as pd
import sklearn

from config import DATA_PATH, MODEL_PATH, REPORTS_DIR, SAMPLE_PATH, SEED
from generate_data import generate_dataset
from src.anomaly_detection import fit_isolation_forest, fit_pca, isolation_scores, pca_errors
from src.defect_prediction import defect_probabilities, fit_defect_classifier
from src.evaluation import evaluate_binary, metrics_table, select_f1_threshold
from src.feature_engineering import FEATURE_COLUMNS
from src.prediction import predict_cycles
from src.preprocessing import chronological_split, validate_dataset
from src.statistical_analysis import build_normal_profile

ARTIFACT_VERSION = 2


def dataset_fingerprint(data):
    """Hash normalized values so changed data invalidate cached model artifacts."""
    return hashlib.sha256(pd.util.hash_pandas_object(data, index=False).values.tobytes()).hexdigest()


def _write_sample(data):
    SAMPLE_PATH.parent.mkdir(parents=True, exist_ok=True)
    data.drop(columns=["is_anomaly", "is_defective", "anomaly_type"], errors="ignore").head(30).to_csv(
        SAMPLE_PATH, index=False)


def load_or_generate_data():
    if not DATA_PATH.exists():
        DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
        generate_dataset().to_csv(DATA_PATH, index=False)
    # Reload after serialization so first-run and later fingerprints agree.
    data = validate_dataset(pd.read_csv(DATA_PATH))
    if not SAMPLE_PATH.exists():
        _write_sample(data)
    return data


def _write_reports(bundle):
    """Export evaluation already stored in the artifact; never refit for reports."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with (REPORTS_DIR / "evaluation.json").open("w", encoding="utf-8") as handle:
        json.dump({"metadata": bundle["metadata"], "thresholds": bundle["thresholds"],
                   "metrics": bundle["metrics"]}, handle, indent=2, allow_nan=False)
    metrics_table(bundle["metrics"]).to_csv(REPORTS_DIR / "model_comparison.csv", index=False)
    bundle["test_predictions"].to_csv(REPORTS_DIR / "test_predictions.csv", index=False)


def _ensure_reports(bundle):
    paths = [REPORTS_DIR / name for name in
             ("evaluation.json", "model_comparison.csv", "test_predictions.csv")]
    if all(path.exists() for path in paths):
        try:
            with paths[0].open(encoding="utf-8") as handle:
                saved_metadata = json.load(handle)["metadata"]
            if (saved_metadata.get("dataset_fingerprint") == bundle["metadata"]["dataset_fingerprint"]
                    and saved_metadata.get("created_at") == bundle["metadata"]["created_at"]):
                return
        except (OSError, ValueError, KeyError, TypeError):
            pass
    _write_reports(bundle)


def train_models(data=None, save=True):
    """Return a self-contained artifact; save=False is useful for experiments/tests."""
    data = load_or_generate_data() if data is None else validate_dataset(data)
    train, validation, test = chronological_split(data)
    normal_train = train.loc[train["is_anomaly"] == 0]
    normal_validation = validation.loc[validation["is_anomaly"] == 0]
    if len(normal_train) < 20 or len(normal_validation) < 10:
        raise ValueError("Need at least 20 normal training and 10 normal validation cycles.")
    if train["is_defective"].nunique() < 2:
        raise ValueError("Training data must include both defective and non-defective cycles.")

    profile = build_normal_profile(normal_train)
    pca_pipeline = fit_pca(normal_train)
    isolation_pipeline = fit_isolation_forest(train)
    defect_pipeline = fit_defect_classifier(train, train["is_defective"])
    thresholds = {
        "z_score": 3.0,
        "pca": float(np.quantile(pca_errors(pca_pipeline, normal_validation), 0.99)),
        "isolation_forest": select_f1_threshold(validation["is_anomaly"],
                                                isolation_scores(isolation_pipeline, validation)),
        "defect": select_f1_threshold(validation["is_defective"],
                                       defect_probabilities(defect_pipeline, validation)),
    }
    splits = {"train": train, "validation": validation, "test": test}
    bundle = {
        "profile": profile,
        "pca_pipeline": pca_pipeline,
        "isolation_pipeline": isolation_pipeline,
        "defect_pipeline": defect_pipeline,
        "thresholds": thresholds,
        "feature_columns": list(FEATURE_COLUMNS),
        "pca_explained_variance": pca_pipeline.named_steps["model"].explained_variance_ratio_.tolist(),
        "feature_importance": pd.DataFrame({
            "feature": FEATURE_COLUMNS,
            "importance": defect_pipeline.named_steps["model"].feature_importances_,
        }).sort_values("importance", ascending=False).reset_index(drop=True),
        "metadata": {
            "artifact_version": ARTIFACT_VERSION,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "seed": SEED, "n_rows": len(data), "normal_training_count": len(normal_train),
            "split_sizes": {name: len(frame) for name, frame in splits.items()},
            "split_boundaries": {name: {"start": str(frame["timestamp"].min()),
                                          "end": str(frame["timestamp"].max())}
                                 for name, frame in splits.items()},
            "dataset_fingerprint": dataset_fingerprint(data),
            "sklearn_version": sklearn.__version__,
            "threshold_policy": {
                "z_score": "Fixed absolute Z-score baseline of 3; not tuned on test data.",
                "pca": "99th percentile reconstruction MSE of known-normal validation cycles.",
                "isolation_forest": "Maximum F1 on labeled validation cycles; fit itself is unsupervised.",
                "defect": "Maximum F1 on validation defect labels; probabilities are not calibrated.",
            },
        },
    }
    predictions = predict_cycles(test, bundle)
    specifications = {
        "z_score": ("is_anomaly", "z_score", "z_score"),
        "pca": ("is_anomaly", "pca_error", "pca"),
        "isolation_forest": ("is_anomaly", "anomaly_score", "isolation_forest"),
        "random_forest": ("is_defective", "defect_probability", "defect"),
    }
    bundle["metrics"] = {
        name: evaluate_binary(predictions[target], predictions[score], thresholds[threshold])
        for name, (target, score, threshold) in specifications.items()
    }
    bundle["test_predictions"] = predictions
    if save:
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = MODEL_PATH.with_suffix(".joblib.tmp")
        joblib.dump(bundle, temporary_path, compress=3)
        temporary_path.replace(MODEL_PATH)
        _write_reports(bundle)
    return bundle


def ensure_artifacts():
    """Bootstrap absent/stale artifacts once; Streamlit caches this resource."""
    data = load_or_generate_data()
    if MODEL_PATH.exists():
        try:
            bundle = joblib.load(MODEL_PATH)
            metadata = bundle["metadata"]
            if (metadata.get("artifact_version") == ARTIFACT_VERSION
                    and metadata.get("dataset_fingerprint") == dataset_fingerprint(data)
                    and metadata.get("sklearn_version") == sklearn.__version__):
                _ensure_reports(bundle)
                return bundle
        except (OSError, ValueError, KeyError, EOFError, ImportError, AttributeError):
            pass
    return train_models(data, save=True)


if __name__ == "__main__":
    result = train_models()
    print(metrics_table(result["metrics"]).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nSaved trained models to {MODEL_PATH}")
    print("Thresholds selected using validation data only; table reports held-out test performance.")
