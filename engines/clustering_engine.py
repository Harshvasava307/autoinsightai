"""Clustering engine: K-Means (with automatic k selection) and Hierarchical (Ward) clustering."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.pipeline import Pipeline

from engines.ml_opportunity_detector import MIN_CLUSTERING_ROWS
from engines.ml_preprocessor import prepare_features
from engines.model_evaluator import build_validation_warnings, evaluate_clustering


def run_clustering(
    df: pd.DataFrame,
    feature_cols: list[str] | None = None,
    schema: pd.DataFrame | None = None,
    n_clusters: int | None = None,
    max_k: int = 6,
    random_state: int = 42,
) -> dict:
    """Run K-Means and Agglomerative Clustering, returning profiles and quality metrics."""
    n_rows = len(df)
    if n_rows < MIN_CLUSTERING_ROWS:
        raise ValueError(
            f"Clustering requires at least {MIN_CLUSTERING_ROWS} rows (got {n_rows})."
        )

    prepared = prepare_features(
        df, feature_cols=feature_cols, schema=schema, scale_numeric=True, numeric_only=True
    )
    if len(prepared.numeric_cols) < 2:
        raise ValueError("Clustering requires at least 2 numeric feature columns.")

    X_scaled = prepared.preprocessor.fit_transform(prepared.X)
    if np.unique(X_scaled, axis=0).shape[0] < 2:
        raise ValueError("Insufficient variation in numeric features to form distinct clusters.")

    max_allowed_k = min(max_k, np.unique(X_scaled, axis=0).shape[0] - 1, n_rows - 1)
    if max_allowed_k < 2:
        raise ValueError("Not enough distinct observations to evaluate 2 or more clusters.")

    k_candidates = [min(max(2, n_clusters), max_allowed_k)] if n_clusters is not None else list(range(2, max_allowed_k + 1))

    leaderboard_rows = []
    best_entry = None
    best_sil = -2.0

    for k in k_candidates:
        km = KMeans(n_clusters=k, n_init="auto", random_state=random_state)
        km_labels = km.fit_predict(X_scaled)
        km_metrics = evaluate_clustering(X_scaled, km_labels)
        leaderboard_rows.append(
            {
                "model": f"K-Means (k={k})",
                "algorithm": "K-Means",
                "n_clusters": k,
                "silhouette": km_metrics["silhouette"],
                "calinski_harabasz": km_metrics["calinski_harabasz"],
                "davies_bouldin": km_metrics["davies_bouldin"],
            }
        )
        sil_score = km_metrics["silhouette"] if km_metrics["silhouette"] is not None else -1.0
        if sil_score > best_sil:
            best_sil = sil_score
            best_entry = ("K-Means", f"K-Means (k={k})", km, km_labels, km_metrics)

        agg = AgglomerativeClustering(n_clusters=k, linkage="ward")
        agg_labels = agg.fit_predict(X_scaled)
        agg_metrics = evaluate_clustering(X_scaled, agg_labels)
        leaderboard_rows.append(
            {
                "model": f"Hierarchical Ward (k={k})",
                "algorithm": "Hierarchical",
                "n_clusters": k,
                "silhouette": agg_metrics["silhouette"],
                "calinski_harabasz": agg_metrics["calinski_harabasz"],
                "davies_bouldin": agg_metrics["davies_bouldin"],
            }
        )
        agg_sil = agg_metrics["silhouette"] if agg_metrics["silhouette"] is not None else -1.0
        if agg_sil > best_sil:
            best_sil = agg_sil
            best_entry = ("Hierarchical", f"Hierarchical Ward (k={k})", agg, agg_labels, agg_metrics)

    # Always keep a fitted KMeans pipeline for predicting cluster assignment on new records.
    chosen_algo, chosen_name, chosen_model, chosen_labels, chosen_metrics = best_entry
    chosen_k = chosen_metrics["n_clusters"]
    if chosen_algo == "K-Means":
        predict_pipeline = Pipeline([("preprocessor", prepared.preprocessor), ("model", chosen_model)])
    else:
        km_for_predict = KMeans(n_clusters=chosen_k, n_init="auto", random_state=random_state).fit(X_scaled)
        predict_pipeline = Pipeline([("preprocessor", prepared.preprocessor), ("model", km_for_predict)])

    leaderboard = pd.DataFrame(leaderboard_rows).sort_values("silhouette", ascending=False).reset_index(drop=True)

    # Cluster profile summary using original (unscaled) numeric values.
    profile_df = prepared.X[prepared.numeric_cols].copy()
    profile_df["cluster"] = chosen_labels
    counts = profile_df.groupby("cluster").size().rename("count")
    means = profile_df.groupby("cluster")[prepared.numeric_cols].mean().round(2)
    cluster_profiles = pd.concat([counts, means], axis=1).reset_index()
    cluster_profiles["share_pct"] = (cluster_profiles["count"] / n_rows * 100.0).round(2)

    assignments = df.copy()
    assignments["cluster"] = chosen_labels

    warnings = build_validation_warnings("clustering", n_rows=n_rows)
    if chosen_algo != "K-Means":
        warnings.append(
            f"Best silhouette score came from {chosen_name}; new-record prediction uses a matching K-Means (k={chosen_k}) centroid model."
        )

    return {
        "task_type": "clustering",
        "target": None,
        "best_model_name": chosen_name,
        "best_pipeline": predict_pipeline,
        "prepared": prepared,
        "metrics": chosen_metrics,
        "leaderboard": leaderboard,
        "feature_importance": pd.DataFrame(columns=["feature", "importance", "importance_pct"]),
        "validation_preview": cluster_profiles,
        "cluster_assignments": assignments,
        "confusion_matrix": None,
        "n_train": int(n_rows),
        "n_test": 0,
        "cv_folds": 0,
        "warnings": warnings,
    }
