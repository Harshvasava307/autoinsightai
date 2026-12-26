"""Feature importance extraction aggregated back to original column names."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline


def _base_feature_name(encoded_name: str) -> str:
    """Map ColumnTransformer output names (e.g. 'cat__Category_SUV') back to source feature."""
    if "__" not in encoded_name:
        return encoded_name
    prefix, rest = encoded_name.split("__", 1)
    if prefix == "num":
        # Collapse expanded datetime parts like Order Date__month back to Order Date.
        if "__" in rest and rest.rsplit("__", 1)[1] in {"year", "month", "dayofweek"}:
            return rest.rsplit("__", 1)[0]
        return rest
    # One-hot encoded categorical names follow '<col>_<value>'.
    return rest


def extract_feature_importance(
    pipeline: Pipeline,
    raw_feature_cols: list[str],
    categorical_cols: list[str] | None = None,
) -> pd.DataFrame:
    """Return normalized feature importances sorted descending by influence."""
    preprocessor = pipeline.named_steps.get("preprocessor")
    model = pipeline.named_steps.get("model")
    if preprocessor is None or model is None:
        return pd.DataFrame(columns=["feature", "importance", "importance_pct"])

    try:
        transformed_names = list(preprocessor.get_feature_names_out())
    except Exception:
        return pd.DataFrame(columns=["feature", "importance", "importance_pct"])

    if hasattr(model, "feature_importances_"):
        raw_scores = np.asarray(model.feature_importances_, dtype=float)
    elif hasattr(model, "coef_"):
        coef = np.asarray(model.coef_, dtype=float)
        if coef.ndim == 2:
            raw_scores = np.mean(np.abs(coef), axis=0)
        else:
            raw_scores = np.abs(coef)
    else:
        return pd.DataFrame(columns=["feature", "importance", "importance_pct"])

    if len(raw_scores) != len(transformed_names):
        return pd.DataFrame(columns=["feature", "importance", "importance_pct"])

    cat_set = sorted(categorical_cols or [], key=len, reverse=True)
    aggregated: dict[str, float] = {}
    for enc_name, score in zip(transformed_names, raw_scores):
        if enc_name.startswith("cat__"):
            rest = enc_name[len("cat__") :]
            base = next((c for c in cat_set if rest == c or rest.startswith(f"{c}_")), rest)
        else:
            base = _base_feature_name(enc_name)
        aggregated[base] = aggregated.get(base, 0.0) + float(score)

    total = sum(aggregated.values())
    rows = []
    for feat, score in aggregated.items():
        pct = (score / total * 100.0) if total > 0 else 0.0
        rows.append(
            {
                "feature": feat,
                "importance": round(score, 6),
                "importance_pct": round(pct, 2),
            }
        )

    out = pd.DataFrame(rows).sort_values("importance", ascending=False).reset_index(drop=True)
    return out
