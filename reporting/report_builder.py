"""Structured BI report builder and custom report templates for Phase 6."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
import pandas as pd

from engines._utils import numeric_series
from engines.analysis_engine import AnalysisResult, run_full_analysis


@dataclass(frozen=True)
class ReportTemplate:
    """Controls which analytical sections and visual accent color appear in a report."""

    key: str
    label: str
    description: str
    accent_hex: str
    include_business: bool = True
    include_trends: bool = True
    include_statistics: bool = True
    include_distributions: bool = True
    include_outliers: bool = True
    include_correlations: bool = True
    include_cross_analysis: bool = True
    include_ml: bool = True
    include_schema: bool = False


REPORT_TEMPLATES: dict[str, ReportTemplate] = {
    "full_bi": ReportTemplate(
        key="full_bi",
        label="Full Business Intelligence Report",
        description="Complete executive, sales, statistical, correlation, outlier, cross-analysis, and ML report.",
        accent_hex="#2457D6",
        include_schema=True,
    ),
    "executive": ReportTemplate(
        key="executive",
        label="Executive Summary",
        description="Concise leadership briefing with KPIs, highlights, top charts, and key caveats.",
        accent_hex="#0F766E",
        include_statistics=False,
        include_distributions=False,
        include_outliers=True,
        include_correlations=False,
        include_cross_analysis=False,
        include_ml=True,
    ),
    "sales_performance": ReportTemplate(
        key="sales_performance",
        label="Sales & Revenue Performance",
        description="Revenue/price/quantity KPIs, regional and product breakdowns, monthly trends, and pivots.",
        accent_hex="#1D4ED8",
        include_statistics=False,
        include_distributions=False,
        include_outliers=True,
        include_correlations=True,
        include_cross_analysis=True,
        include_ml=False,
    ),
    "technical_analytics": ReportTemplate(
        key="technical_analytics",
        label="Technical & ML Analytics",
        description="Full descriptive statistics, percentiles, correlations, outliers, schema, and ML validation.",
        accent_hex="#4338CA",
        include_business=False,
        include_trends=False,
        include_schema=True,
    ),
}


@dataclass
class ReportContent:
    """Unified, format-agnostic report payload consumed by PDF and Excel generators."""

    title: str
    subtitle: str
    company: str
    author: str
    generated_at: str
    template: ReportTemplate
    dataset_name: str
    dataset_type: str
    row_count: int
    column_count: int
    executive_summary: str
    kpis: list[dict[str, str]]
    highlights: list[str]
    warnings: list[str]
    overall_summary: pd.DataFrame
    grouped_tables: dict[str, pd.DataFrame]
    trend_tables: dict[str, pd.DataFrame]
    statistics: pd.DataFrame
    percentiles: pd.DataFrame
    outlier_summary: pd.DataFrame
    outlier_observations: pd.DataFrame
    correlation_pairs: pd.DataFrame
    pearson_matrix: pd.DataFrame
    cross_tables: dict[str, pd.DataFrame]
    schema_table: pd.DataFrame
    ml_summary: dict | None = None
    extra_sections: list[str] = field(default_factory=list)

    def preview_text(self) -> str:
        """Return a readable plain-text preview of the assembled report."""
        lines = [
            f"{self.title}",
            f"Template: {self.template.label}  ·  Dataset: {self.dataset_name} ({self.dataset_type})",
            f"Generated: {self.generated_at}  ·  Rows: {self.row_count:,}  ·  Columns: {self.column_count:,}",
            "=" * 72,
            "",
            "EXECUTIVE SUMMARY",
            self.executive_summary,
            "",
            "KEY PERFORMANCE INDICATORS",
        ]
        for k in self.kpis:
            lines.append(f"  • {k['label']}: {k['value']} ({k['sub']})")
        if self.highlights:
            lines.extend(["", "KEY FINDINGS"])
            for h in self.highlights[:10]:
                lines.append(f"  • {h}")
        if self.ml_summary:
            lines.extend(
                [
                    "",
                    "MACHINE LEARNING SUMMARY",
                    f"  • Task: {self.ml_summary['task_type'].title()} (Target: {self.ml_summary.get('target') or 'Unsupervised'})",
                    f"  • Best model: {self.ml_summary['best_model_name']}",
                    f"  • Metrics: {self.ml_summary['metrics']}",
                ]
            )
        if self.warnings:
            lines.extend(["", "IMPORTANT CAVEATS"])
            for w in self.warnings:
                lines.append(f"  ! {w}")
        return "\n".join(lines)


def _fmt_kpi(val: float) -> str:
    if abs(val) >= 1_000_000:
        return f"{val / 1_000_000:,.2f}M"
    if abs(val) >= 1_000:
        return f"{val:,.0f}"
    if float(val).is_integer():
        return f"{int(val):,}"
    return f"{val:,.2f}"


def _extract_kpis(df: pd.DataFrame, col_info: dict) -> list[dict[str, str]]:
    kpis = [
        {"label": "Total Records", "value": f"{len(df):,}", "sub": f"{len(df.columns)} columns"},
    ]
    if df.empty:
        return kpis

    missing_pct = float(df.isna().sum().sum() / max(df.size, 1) * 100.0)
    kpis.append({"label": "Data Completeness", "value": f"{100.0 - missing_pct:.1f}%", "sub": f"{missing_pct:.1f}% missing"})

    if col_info["revenue_cols"]:
        c = col_info["revenue_cols"][0]
        vals = numeric_series(df[c]).dropna()
        if not vals.empty:
            kpis.append({"label": f"Total {c}", "value": _fmt_kpi(float(vals.sum())), "sub": "Cumulative sum"})
    if col_info["price_cols"]:
        c = col_info["price_cols"][0]
        vals = numeric_series(df[c]).dropna()
        if not vals.empty:
            kpis.append({"label": f"Average {c}", "value": _fmt_kpi(float(vals.mean())), "sub": "Mean value"})
    if col_info["quantity_cols"]:
        c = col_info["quantity_cols"][0]
        vals = numeric_series(df[c]).dropna()
        if not vals.empty:
            kpis.append({"label": f"Total {c}", "value": _fmt_kpi(float(vals.sum())), "sub": "Units"})

    # Fill up to 6 KPI slots using other measure columns if needed.
    used = {k["label"] for k in kpis}
    for c in col_info["measure_cols"]:
        if len(kpis) >= 6:
            break
        label = f"Total {c}"
        if label in used or f"Average {c}" in used:
            continue
        vals = numeric_series(df[c]).dropna()
        if not vals.empty:
            kpis.append({"label": label, "value": _fmt_kpi(float(vals.sum())), "sub": "Sum"})
            used.add(label)

    return kpis[:6]


def _compose_executive_summary(
    dataset_name: str,
    result: AnalysisResult,
    kpis: list[dict[str, str]],
    ml_summary: dict | None,
) -> str:
    dtype = result.classification.get("primary_type", "Analytical")
    parts = [
        f"This automated report analyzes the '{dataset_name}' dataset "
        f"({result.row_count:,} records across {result.column_count:,} columns), "
        f"classified heuristically as a {dtype} dataset."
    ]
    if len(kpis) > 2:
        kpi_bits = ", ".join(f"{k['label']} = {k['value']}" for k in kpis[2:5])
        parts.append(f"Key metrics include {kpi_bits}.")
    if result.highlights:
        parts.append(f"Notable finding: {result.highlights[0]}")
    if ml_summary:
        task = ml_summary["task_type"].title()
        best = ml_summary["best_model_name"]
        target = ml_summary.get("target") or "unsupervised segments"
        parts.append(
            f"Machine learning experimentation ({task} for '{target}') selected {best} based on hold-out validation."
        )
    parts.append(
        "All statistical associations and model results should be validated against business context before action; "
        "correlation does not imply causation."
    )
    return " ".join(parts)


def build_report_content(
    df: pd.DataFrame,
    dataset_name: str = "Dataset",
    analysis_result: AnalysisResult | None = None,
    ml_experiment=None,
    template_key: str = "full_bi",
    custom_title: str | None = None,
    company: str = "",
    author: str = "AutoInsight AI",
    include_ml: bool = True,
) -> ReportContent:
    """Assemble structured business intelligence content ready for PDF or Excel export."""
    template = REPORT_TEMPLATES.get(template_key, REPORT_TEMPLATES["full_bi"])
    result = analysis_result if analysis_result is not None else run_full_analysis(df, dataset_name=dataset_name)
    col_info = result.column_groups
    kpis = _extract_kpis(df, col_info)

    ml_summary = None
    if include_ml and template.include_ml and ml_experiment is not None:
        ml_summary = {
            "task_type": ml_experiment.task_type,
            "target": ml_experiment.target,
            "best_model_name": ml_experiment.best_model_name,
            "metrics": dict(ml_experiment.metrics),
            "leaderboard": ml_experiment.leaderboard,
            "feature_importance": ml_experiment.feature_importance,
            "validation_preview": ml_experiment.validation_preview,
            "confusion_matrix": ml_experiment.confusion_matrix,
            "n_train": ml_experiment.n_train,
            "n_test": ml_experiment.n_test,
            "cv_folds": ml_experiment.cv_folds,
            "warnings": list(ml_experiment.warnings),
        }

    warnings = list(result.warnings)
    warnings.append(
        "Statistical correlations and ML feature importances reflect association, not causation."
    )
    if ml_summary:
        for w in ml_summary["warnings"]:
            if w not in warnings:
                warnings.append(w)

    title = custom_title.strip() if custom_title and custom_title.strip() else f"{dataset_name} — {template.label}"
    subtitle = f"Automated Business Intelligence & Analytics Report  ·  {template.label}"
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M")

    cross_tables: dict[str, pd.DataFrame] = {}
    if template.include_cross_analysis:
        cross_tables.update(result.cross_analysis.get("pivots", {}))
        cross_tables.update(result.cross_analysis.get("crosstabs", {}))

    return ReportContent(
        title=title,
        subtitle=subtitle,
        company=company.strip(),
        author=author.strip() or "AutoInsight AI",
        generated_at=generated_at,
        template=template,
        dataset_name=dataset_name,
        dataset_type=result.classification.get("primary_type", "Unknown"),
        row_count=result.row_count,
        column_count=result.column_count,
        executive_summary=_compose_executive_summary(dataset_name, result, kpis, ml_summary),
        kpis=kpis,
        highlights=list(result.highlights),
        warnings=warnings,
        overall_summary=result.aggregations.get("overall", pd.DataFrame()) if template.include_business else pd.DataFrame(),
        grouped_tables=dict(result.aggregations.get("grouped", {})) if template.include_business else {},
        trend_tables=dict(result.aggregations.get("time_trends", {})) if template.include_trends else {},
        statistics=result.statistics if template.include_statistics else pd.DataFrame(),
        percentiles=result.distributions.get("percentiles_table", pd.DataFrame()) if template.include_distributions else pd.DataFrame(),
        outlier_summary=result.outliers.get("summary", pd.DataFrame()) if template.include_outliers else pd.DataFrame(),
        outlier_observations=result.outliers.get("observations", pd.DataFrame()) if template.include_outliers else pd.DataFrame(),
        correlation_pairs=result.correlations.get("pairs", pd.DataFrame()) if template.include_correlations else pd.DataFrame(),
        pearson_matrix=result.correlations.get("pearson_matrix", pd.DataFrame()) if template.include_correlations else pd.DataFrame(),
        cross_tables=cross_tables,
        schema_table=result.schema if template.include_schema else pd.DataFrame(),
        ml_summary=ml_summary,
    )
