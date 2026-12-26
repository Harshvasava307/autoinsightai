"""Prediction engine for scoring new records using fitted Phase 5 ML pipelines."""

from __future__ import annotations

import numpy as np
import pandas as pd

from engines.ml_preprocessor import transform_new_records


def predict_records(experiment, records: pd.DataFrame | list[dict] | dict) -> pd.DataFrame:
    """Generate predictions (and class probabilities when available) for new input records."""
    if experiment.best_pipeline is None or experiment.prepared is None:
        raise ValueError("No fitted model pipeline is available for prediction.")

    if isinstance(records, dict):
        input_df = pd.DataFrame([records])
    elif isinstance(records, list):
        input_df = pd.DataFrame(records)
    elif isinstance(records, pd.DataFrame):
        input_df = records.copy()
    else:
        raise TypeError("records must be a dict, list of dicts, or pandas DataFrame.")

    if input_df.empty:
        raise ValueError("No input records provided for prediction.")

    aligned = transform_new_records(input_df, experiment.prepared)
    preds = experiment.best_pipeline.predict(aligned)

    output = input_df.reset_index(drop=True).copy()
    if experiment.task_type == "clustering":
        output["predicted_cluster"] = preds
    else:
        output["prediction"] = (
            np.round(preds.astype(float), 4) if experiment.task_type == "regression" else preds
        )

    model = experiment.best_pipeline.named_steps.get("model")
    if experiment.task_type == "classification" and hasattr(model, "predict_proba"):
        try:
            probs = experiment.best_pipeline.predict_proba(aligned)
            output["confidence_pct"] = np.round(np.max(probs, axis=1) * 100.0, 2)
        except Exception:
            pass

    return output
