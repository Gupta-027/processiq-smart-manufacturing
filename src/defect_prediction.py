"""A supervised model for defect risk, distinct from anomaly detection."""

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from config import SEED
from src.feature_engineering import build_features


def fit_defect_classifier(train, targets):
    pipeline = Pipeline([
        ("features", FunctionTransformer(build_features, validate=False)),
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        # Scaling is unnecessary for a forest but keeps preprocessing explicit.
        ("scaler", StandardScaler()),
        ("model", RandomForestClassifier(
            n_estimators=250, max_depth=12, min_samples_leaf=5,
            # Tree probabilities are accumulated in a fixed order. Parallel
            # summation can move a score a few floating-point bits across a
            # validation-selected threshold and change its binary prediction.
            class_weight="balanced", random_state=SEED, n_jobs=1,
        )),
    ])
    return pipeline.fit(train, targets)


def defect_probabilities(pipeline, data):
    classes = pipeline.named_steps["model"].classes_
    probabilities = pipeline.predict_proba(data)
    if 1 not in classes:
        return probabilities[:, 0] * 0.0
    return probabilities[:, list(classes).index(1)]
