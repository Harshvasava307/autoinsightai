"""Validation and metric evaluation helpers for regression, classification, and clustering."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    calinski_harabasz_score,
    confusion_matrix,
    davies_bouldin_score,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    root_mean_squared_error,
    silhouette_score,
)

from engines._utils import safe_float


def evaluate_regression(y_true, y_pred) -> dict:
    """Compute regression evaluation metrics (R², RMSE, MAE, MAPE)."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)

    r2 = float(r2_score(y_t, y_p)) if len(y_t) >= 2 and np.var(y_t) > 0 else None
    rmse = float(root_mean_squared_error(y_t, y_p))
    mae = float(mean_absolute_error(y_t, y_p))

    non_zero = y_t != 0
    mape = float(np.mean(np.abs((y_t[non_zero] - y_p[non_zero]) / y_t[non_zero])) * 100.0) if np.any(non_zero) else None

    return {
        "r2": safe_float(r2, 4),
        "rmse": safe_float(rmse, 4),
        "mae": safe_float(mae, 4),
        "mape_pct": safe_float(mape, 2),
    }


def evaluate_classification(y_true, y_pred, labels: list | None = None) -> dict:
    """Compute classification metrics (accuracy, weighted precision/recall/F1, confusion matrix)."""
    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, average="weighted", zero_division=0))
    rec = float(recall_score(y_true, y_pred, average="weighted", zero_division=0))
    f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))

    class_labels = labels if labels is not None else sorted(set(map(str, y_true)) | set(map(str, y_pred)))
    cm = confusion_matrix(
        [str(x) for x in y_true],
        [str(x) for x in y_pred],
        labels=class_labels,
    )
    cm_df = pd.DataFrame(
        cm,
        index=[f"Actual: {lbl}" for lbl in class_labels],
        columns=[f"Pred: {lbl}" for lbl in class_labels],
    )
    return {
        "accuracy": safe_float(acc, 4),
        "precision": safe_float(prec, 4),
        "recall": safe_float(rec, 4),
        "f1": safe_float(f1, 4),
        "confusion_matrix": cm_df,
        "labels": class_labels,
    }


def evaluate_clustering(X_transformed: np.ndarray, labels: np.ndarray) -> dict:
    """Compute internal clustering quality metrics (Silhouette, Calinski-Harabasz, Davies-Bouldin)."""
    unique_labels = np.unique(labels)
    n_clusters = len(unique_labels)
    n_samples = len(labels)
    if n_clusters < 2 or n_clusters >= n_samples:
        return {
            "n_clusters": int(n_clusters),
            "silhouette": None,
            "calinski_harabasz": None,
            "davies_bouldin": None,
        }
    return {
        "n_clusters": int(n_clusters),
        "silhouette": safe_float(silhouette_score(X_transformed, labels), 4),
        "calinski_harabasz": safe_float(calinski_harabasz_score(X_transformed, labels), 2),
        "davies_bouldin": safe_float(davies_bouldin_score(X_transformed, labels), 4),
    }


def build_validation_warnings(
    task_type: str,
    n_rows: int,
    n_test: int = 0,
    train_score: float | None = None,
    test_score: float | None = None,
) -> list[str]:
    """Generate honest validation caveats so users never over-interpret ML metrics."""
    warnings = [
        "Correlation is not causation: feature relationships indicate predictive association, not causal effect."
    ]
    if task_type in {"regression", "classification"}:
        if n_rows < 40:
            warnings.append(
                f"Small dataset ({n_rows} rows, {n_test} test rows): hold-out scores can fluctuate widely; collect more data before production use."
            )
        elif n_test < 15:
            warnings.append(
                f"Small validation split ({n_test} test rows): treat metrics as directional estimates."
            )
        if train_score is not None and test_score is not None and (train_score - test_score) >= 0.20:
            warnings.append(
                f"Possible overfitting detected: train score ({train_score:.3f}) is much higher than test score ({test_score:.3f})."
            )
    elif task_type == "clustering":
        warnings.append(
            "Clusters are unsupervised similarity groupings and should be validated against domain knowledge."
        )
    return warnings
