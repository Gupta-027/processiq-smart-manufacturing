"""Calculate metrics from predictions; never select thresholds on the test set."""

import numpy as np
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix, f1_score,
    precision_recall_curve, precision_score, recall_score, roc_auc_score, roc_curve,
)


def select_f1_threshold(y_true, scores):
    """Maximize validation F1 over distinct scores (higher score = positive)."""
    y_true, scores = np.asarray(y_true), np.asarray(scores, dtype=float)
    if len(np.unique(y_true)) < 2:
        raise ValueError("Threshold selection needs both target classes in validation data.")
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    denominator = precision[:-1] + recall[:-1]
    f1 = np.divide(2 * precision[:-1] * recall[:-1], denominator,
                   out=np.zeros_like(denominator), where=denominator != 0)
    return float(thresholds[int(np.argmax(f1))])


def evaluate_binary(y_true, scores, threshold):
    """Metrics and plotting arrays for a single, already frozen threshold."""
    y_true, scores = np.asarray(y_true, dtype=int), np.asarray(scores, dtype=float)
    predicted = (scores >= threshold).astype(int)
    matrix = confusion_matrix(y_true, predicted, labels=[0, 1])
    tn, fp, fn, tp = matrix.ravel()
    both_classes = len(np.unique(y_true)) == 2
    precision, recall, pr_thresholds = precision_recall_curve(y_true, scores)
    if both_classes:
        fpr, tpr, roc_thresholds = roc_curve(y_true, scores)
        # The first ROC threshold is infinity; null is portable in saved JSON.
        roc_thresholds = [float(x) if np.isfinite(x) else None for x in roc_thresholds]
        roc_auc = float(roc_auc_score(y_true, scores))
    else:
        fpr, tpr, roc_thresholds, roc_auc = [], [], [], None
    return {
        "accuracy": float(accuracy_score(y_true, predicted)),
        "precision": float(precision_score(y_true, predicted, zero_division=0)),
        "recall": float(recall_score(y_true, predicted, zero_division=0)),
        "f1": float(f1_score(y_true, predicted, zero_division=0)),
        "roc_auc": roc_auc,
        "average_precision": float(average_precision_score(y_true, scores)) if y_true.sum() else 0.0,
        "false_positive_rate": float(fp / (fp + tn)) if fp + tn else 0.0,
        "false_negative_rate": float(fn / (fn + tp)) if fn + tp else 0.0,
        "confusion_matrix": matrix.tolist(),
        "roc_curve": {"fpr": np.asarray(fpr).tolist(), "tpr": np.asarray(tpr).tolist(),
                      "thresholds": roc_thresholds},
        "precision_recall_curve": {"precision": precision.tolist(), "recall": recall.tolist(),
                                   "thresholds": pr_thresholds.tolist()},
        "support": int(len(y_true)),
        "positive_count": int(y_true.sum()),
        "threshold": float(threshold),
    }


def metrics_table(metrics):
    """A flat table shared by saved reports and the dashboard."""
    import pandas as pd

    columns = ["accuracy", "precision", "recall", "f1", "roc_auc", "average_precision",
               "false_positive_rate", "false_negative_rate", "threshold", "support"]
    return pd.DataFrame([
        {"model": name, **{key: values[key] for key in columns}}
        for name, values in metrics.items()
    ])
