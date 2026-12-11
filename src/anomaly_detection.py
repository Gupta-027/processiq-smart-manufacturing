"""Two multivariate detectors with reusable, train-only preprocessing."""

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from config import SEED
from src.feature_engineering import build_features


def _pipeline(estimator):
    return Pipeline([
        ("features", FunctionTransformer(build_features, validate=False)),
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scaler", StandardScaler()),
        ("model", estimator),
    ])


def fit_pca(normal_train):
    """Learn the normal subspace, retaining at least 95% training variance."""
    pipeline = _pipeline(PCA(n_components=0.95, svd_solver="full"))
    return pipeline.fit(normal_train)


def fit_isolation_forest(train):
    """Fit without labels; rare points generally need fewer isolation splits."""
    pipeline = _pipeline(IsolationForest(
        n_estimators=200, max_samples="auto", contamination="auto",
        random_state=SEED, n_jobs=-1,
    ))
    return pipeline.fit(train)


def pca_reconstruction(pipeline, data):
    """Return standardized observations and their PCA reconstructions."""
    scaled = pipeline[:-1].transform(data)
    model = pipeline.named_steps["model"]
    reconstructed = model.inverse_transform(model.transform(scaled))
    return scaled, reconstructed


def pca_errors(pipeline, data):
    scaled, reconstructed = pca_reconstruction(pipeline, data)
    return np.mean((scaled - reconstructed) ** 2, axis=1)


def isolation_scores(pipeline, data):
    """Higher means more unusual, unlike sklearn's original score_samples."""
    return -pipeline.score_samples(data)
