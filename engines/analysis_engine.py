"""Unified Phase 3 analysis orchestrator and result container."""

from __future__ import annotations

from dataclasses import dataclass, field
import pandas as pd

from core.schema_detector import classify_dataset, detect_schema
from engines._utils import identify_columns
from engines.aggregation_engine import run_aggregations
from engines.correlation_engine import compute_correlations
from engines.cross_analysis_engine import run_cross_analysis
from engines.distribution_engine import analyze_distributions
from engines.outlier_engine import detect_outliers
from engines.statistics_engine import compute_statistics


@dataclass
class AnalysisResult:
    """Unified output of all Phase 3 statistical and analytical engines."""

    dataset_name: str
    row_count: int
    column_count: int
    schema: pd.DataFrame
    classification: dict
    column_groups: dict
    statistics: pd.DataFrame
    aggregations: dict
    distributions: dict
    outliers: dict
    correlations: dict
    cross_analysis: dict
    highlights: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        """Return a plain dictionary representation for downstream modules."""
        return {
            "dataset_name": self.dataset_name,
            "row_count": self.row_count,
            "column_count": self.column_count,
            "schema": self.schema,
            "classification": self.classification,
            "column_groups": self.column_groups,
            "statistics": self.statistics,
            "aggregations": self.aggregations,
            "distributions": self.distributions,
            "outliers": self.outliers,
            "correlations": self.correlations,
            "cross_analysis": self.cross_analysis,
            "highlights": list(self.highlights),
            "warnings": list(self.warnings),
        }

    def summary_text(self) -> str:
        """Render a readable executive summary of automated Phase 3 findings."""
        lines = [
            f"AUTOMATED ANALYSIS SUMMARY: {self.dataset_name}",
            "=" * 72,
            f"Dataset type:         {self.classification.get('primary_type', 'Unknown')}",
            f"Dimensions:           {self.row_count:,} rows × {self.column_count:,} columns",
            f"Numeric measures:     {len(self.column_groups.get('measure_cols', []))}",
            f"Datetime columns:     {len(self.column_groups.get('datetime_cols', []))}",
            f"Categorical groups:   {len(self.column_groups.get('groupable_cols', []))}",
            "",
            "KEY AUTOMATED HIGHLIGHTS",
            "-" * 72,
        ]
        if self.highlights:
            for item in self.highlights:
                lines.append(f"• {item}")
        else:
            lines.append("No notable automated highlights were generated for this dataset.")

        if self.warnings:
            lines.extend(["", "NOTES & LIMITATIONS", "-" * 72])
            for note in self.warnings:
                lines.append(f"! {note}")

        return "\n".join(lines)


def run_full_analysis(
    df: pd.DataFrame,
    dataset_name: str = "Dataset",
    schema: pd.DataFrame | None = None,
    classification: dict | None = None,
    iqr_multiplier: float = 1.5,
    z_threshold: float = 3.0,
    bins: int = 10,
) -> AnalysisResult:
    """Run all Phase 3 analytical engines on a dataset and return an AnalysisResult."""
    schema_df = schema if schema is not None else detect_schema(df)
    class_info = classification if classification is not None else classify_dataset(df, schema_df)
    col_groups = identify_columns(df, schema_df)

    warnings: list[str] = []
    if df.empty or len(df.columns) == 0:
        warnings.append("Dataset is empty; analytical engines returned empty results.")
    else:
        if not col_groups["measure_cols"]:
            warnings.append("No non-identifier numeric measures detected for aggregation, correlation, or outlier analysis.")
        elif len(col_groups["measure_cols"]) < 2:
            warnings.append("Fewer than two numeric measures detected; correlation analysis requires at least two.")
        if not col_groups["groupable_cols"]:
            warnings.append("No multi-valued categorical columns detected for grouped or cross-tab analysis.")

    statistics_df = compute_statistics(df, schema=schema_df)
    aggregations = run_aggregations(df, schema=schema_df)
    distributions = analyze_distributions(df, schema=schema_df, bins=bins)
    outliers = detect_outliers(
        df,
        schema=schema_df,
        iqr_multiplier=iqr_multiplier,
        z_threshold=z_threshold,
    )
    correlations = compute_correlations(df, schema=schema_df)
    cross_analysis = run_cross_analysis(df, schema=schema_df)

    highlights: list[str] = []
    highlights.extend(aggregations.get("insights", []))
    highlights.extend(correlations.get("insights", []))
    highlights.extend(outliers.get("insights", []))

    return AnalysisResult(
        dataset_name=dataset_name,
        row_count=int(len(df)),
        column_count=int(len(df.columns)),
        schema=schema_df,
        classification=class_info,
        column_groups=col_groups,
        statistics=statistics_df,
        aggregations=aggregations,
        distributions=distributions,
        outliers=outliers,
        correlations=correlations,
        cross_analysis=cross_analysis,
        highlights=highlights,
        warnings=warnings,
    )


def analyze_workspace(datasets: dict[str, pd.DataFrame]) -> dict[str, AnalysisResult]:
    """Run full Phase 3 analysis across every dataset in a workspace dictionary."""
    return {
        name: run_full_analysis(df, dataset_name=name)
        for name, df in datasets.items()
    }
