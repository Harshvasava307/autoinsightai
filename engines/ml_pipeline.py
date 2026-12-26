"""Unified Phase 5 ML experimentation orchestrator and ExperimentResult container."""

from __future__ import annotations

from dataclasses import dataclass, field
import pandas as pd

from core.schema_detector import detect_schema
from engines.classification_engine import run_classification
from engines.clustering_engine import run_clustering
from engines.ml_opportunity_detector import MLOpportunity, detect_ml_opportunities
from engines.prediction_engine import predict_records
from engines.regression_engine import run_regression


@dataclass
class ExperimentResult:
    """Unified output of a Phase 5 ML experiment (regression, classification, or clustering)."""

    dataset_name: str
    task_type: str
    target: str | None
    best_model_name: str
    metrics: dict
    leaderboard: pd.DataFrame
    feature_importance: pd.DataFrame
    validation_preview: pd.DataFrame
    confusion_matrix: pd.DataFrame | None
    n_train: int
    n_test: int
    cv_folds: int
    warnings: list[str] = field(default_factory=list)
    best_pipeline: object = None
    prepared: object = None
    cluster_assignments: pd.DataFrame | None = None

    def predict(self, records: pd.DataFrame | list[dict] | dict) -> pd.DataFrame:
        """Predict target values or cluster assignments for new record(s)."""
        return predict_records(self, records)

    def summary_text(self) -> str:
        """Render an honest, validation-focused summary of the ML experiment."""
        lines = [
            f"ML EXPERIMENT SUMMARY: {self.dataset_name}",
            "=" * 72,
            f"Task type:            {self.task_type.title()}",
            f"Target variable:      {self.target or '(Unsupervised clustering)'}",
            f"Best model:           {self.best_model_name}",
            f"Training rows:        {self.n_train:,}",
            f"Hold-out test rows:   {self.n_test:,}",
            f"Cross-validation:     {f'{self.cv_folds}-fold' if self.cv_folds else 'Not run (insufficient rows)'}",
            "",
            "VALIDATION METRICS",
            "-" * 72,
        ]
        for key, value in self.metrics.items():
            label = key.replace("_", " ").title()
            lines.append(f"  {label:<22}: {value if value is not None else 'N/A'}")

        if not self.feature_importance.empty:
            lines.extend(["", "TOP INFLUENTIAL VARIABLES", "-" * 72])
            for _, row in self.feature_importance.head(8).iterrows():
                lines.append(f"  • {row['feature']}: {row['importance_pct']:.1f}%")

        if self.warnings:
            lines.extend(["", "VALIDATION & INTERPRETATION CAVEATS", "-" * 72])
            for w in self.warnings:
                lines.append(f"  ! {w}")

        return "\n".join(lines)


def run_ml_experiment(
    df: pd.DataFrame,
    task_type: str,
    target_col: str | None = None,
    feature_cols: list[str] | None = None,
    dataset_name: str = "Dataset",
    schema: pd.DataFrame | None = None,
    n_clusters: int | None = None,
    test_size: float = 0.25,
    random_state: int = 42,
) -> ExperimentResult:
    """Execute a validated Phase 5 ML experiment for regression, classification, or clustering."""
    schema_df = schema if schema is not None else detect_schema(df)
    task = task_type.lower().strip()

    if task == "regression":
        if not target_col:
            raise ValueError("Regression requires a target column.")
        raw = run_regression(
            df, target_col=target_col, feature_cols=feature_cols,
            schema=schema_df, test_size=test_size, random_state=random_state,
        )
    elif task == "classification":
        if not target_col:
            raise ValueError("Classification requires a target column.")
        raw = run_classification(
            df, target_col=target_col, feature_cols=feature_cols,
            schema=schema_df, test_size=test_size, random_state=random_state,
        )
    elif task == "clustering":
        raw = run_clustering(
            df, feature_cols=feature_cols, schema=schema_df,
            n_clusters=n_clusters, random_state=random_state,
        )
    else:
        raise ValueError(f"Unsupported task_type '{task_type}'. Use regression, classification, or clustering.")

    return ExperimentResult(
        dataset_name=dataset_name,
        task_type=raw["task_type"],
        target=raw["target"],
        best_model_name=raw["best_model_name"],
        metrics=raw["metrics"],
        leaderboard=raw["leaderboard"],
        feature_importance=raw["feature_importance"],
        validation_preview=raw["validation_preview"],
        confusion_matrix=raw.get("confusion_matrix"),
        n_train=raw["n_train"],
        n_test=raw["n_test"],
        cv_folds=raw["cv_folds"],
        warnings=raw["warnings"],
        best_pipeline=raw["best_pipeline"],
        prepared=raw["prepared"],
        cluster_assignments=raw.get("cluster_assignments"),
    )


def run_auto_ml(
    df: pd.DataFrame,
    dataset_name: str = "Dataset",
    schema: pd.DataFrame | None = None,
) -> tuple[list[MLOpportunity], ExperimentResult | None, list[str]]:
    """Detect ML opportunities and automatically execute the top-ranked viable experiment."""
    detected = detect_ml_opportunities(df, schema=schema)
    opps: list[MLOpportunity] = detected["opportunities"]
    notes: list[str] = detected["notes"]
    if not opps:
        return opps, None, notes

    top = opps[0]
    experiment = run_ml_experiment(
        df,
        task_type=top.task_type,
        target_col=top.target,
        feature_cols=top.features,
        dataset_name=dataset_name,
        schema=schema,
    )
    return opps, experiment, notes
