"""Unusual business pattern and anomaly detection engine."""

from __future__ import annotations

from dataclasses import dataclass
import pandas as pd

from engines._utils import format_number
from engines.analysis_engine import AnalysisResult, run_full_analysis


@dataclass
class BusinessAnomaly:
    """A single grounded unusual business or data-quality pattern."""

    category: str  # "Value Outlier" | "Period Spike/Drop" | "Concentration Risk" | "Data Quality"
    severity: str  # "High" | "Medium" | "Low"
    title: str
    description: str
    evidence: str
    recommendation: str


def detect_business_anomalies(
    df: pd.DataFrame,
    analysis_result: AnalysisResult | None = None,
    pct_change_threshold: float = 25.0,
    concentration_threshold: float = 45.0,
    missing_pct_threshold: float = 15.0,
) -> list[BusinessAnomaly]:
    """Identify unusual patterns across values, trends, concentration, and data quality."""
    result = analysis_result if analysis_result is not None else run_full_analysis(df)
    anomalies: list[BusinessAnomaly] = []

    if df.empty:
        return anomalies

    # 1. Duplicate rows & high missingness.
    dup_count = int(df.duplicated().sum())
    if dup_count > 0:
        dup_pct = dup_count / max(len(df), 1) * 100.0
        anomalies.append(
            BusinessAnomaly(
                category="Data Quality",
                severity="High" if dup_pct >= 5.0 else "Medium",
                title=f"{dup_count:,} duplicate record(s) detected",
                description=f"Approximately {dup_pct:.1f}% of rows are exact duplicates, which can inflate totals and skew averages.",
                evidence=f"{dup_count:,} duplicate rows out of {len(df):,} total records.",
                recommendation="Review source ingestion logic and confirm whether duplicate rows represent legitimate repeat events or double-counted records.",
            )
        )

    for col in df.columns:
        miss_count = int(df[col].isna().sum())
        miss_pct = miss_count / max(len(df), 1) * 100.0
        if miss_pct >= missing_pct_threshold:
            anomalies.append(
                BusinessAnomaly(
                    category="Data Quality",
                    severity="High" if miss_pct >= 30.0 else "Medium",
                    title=f"High missing values in '{col}'",
                    description=f"Column '{col}' is missing {miss_pct:.1f}% of its values, which can bias summaries and models.",
                    evidence=f"{miss_count:,} missing of {len(df):,} rows ({miss_pct:.1f}%).",
                    recommendation=f"Audit data capture for '{col}' and decide whether imputation, exclusion, or upstream fixes are appropriate.",
                )
            )

    # 2. Univariate value outliers (from Phase 3 outlier engine).
    obs_df = result.outliers.get("observations")
    summary_df = result.outliers.get("summary")
    if summary_df is not None and not summary_df.empty:
        for _, row in summary_df.iterrows():
            iqr_cnt = int(row.get("iqr_outliers", 0) or 0)
            z_cnt = int(row.get("zscore_outliers", 0) or 0)
            if iqr_cnt == 0 and z_cnt == 0:
                continue
            col = str(row["column"])
            sample_detail = ""
            if obs_df is not None and not obs_df.empty:
                col_obs = obs_df[obs_df["column"] == col].drop_duplicates(subset=["row_index"]).head(2)
                if not col_obs.empty:
                    vals = ", ".join(
                        f"{format_number(float(r['value']))} ({r['direction']})" for _, r in col_obs.iterrows()
                    )
                    sample_detail = f" Notable examples: {vals}."
            severity = "High" if (z_cnt >= 1 or (row.get("iqr_outlier_pct", 0) or 0) >= 10.0) else "Medium"
            anomalies.append(
                BusinessAnomaly(
                    category="Value Outlier",
                    severity=severity,
                    title=f"Unusual '{col}' observations",
                    description=f"Detected {iqr_cnt} IQR outlier(s) and {z_cnt} extreme Z-score outlier(s) in '{col}'.{sample_detail}",
                    evidence=f"IQR normal range: {format_number(row.get('iqr_lower'))} to {format_number(row.get('iqr_upper'))}.",
                    recommendation=f"Inspect flagged '{col}' records to distinguish genuine exceptional cases (e.g. luxury/bulk items) from data-entry errors.",
                )
            )

    # 3. Period-over-period spikes or drops in monthly trends.
    for title, trend_df in result.aggregations.get("time_trends", {}).items():
        if trend_df.empty or "period_change_pct" not in trend_df.columns:
            continue
        changes = trend_df.dropna(subset=["period_change_pct"])
        for _, row in changes.iterrows():
            pct = float(row["period_change_pct"])
            if abs(pct) >= pct_change_threshold:
                direction = "surge" if pct > 0 else "drop"
                anomalies.append(
                    BusinessAnomaly(
                        category="Period Spike/Drop",
                        severity="High" if abs(pct) >= 50.0 else "Medium",
                        title=f"Sharp {direction} in {title} ({row['period']})",
                        description=f"{title} experienced a {abs(pct):.1f}% {'increase' if pct > 0 else 'decrease'} in {row['period']} compared to the prior month.",
                        evidence=f"Period {row['period']}: MoM change = {pct:+.1f}% (n={int(row['count'])} records).",
                        recommendation="Investigate seasonality, promotions, pricing shifts, or missing records during this period.",
                    )
                )

    # 4. High concentration risk in grouped totals.
    for title, tbl in result.aggregations.get("grouped", {}).items():
        if tbl.empty or "share_pct" not in tbl.columns or not title.lower().startswith("total"):
            continue
        if len(tbl) < 2:
            continue
        top_row = tbl.iloc[0]
        share = float(top_row["share_pct"])
        if share >= concentration_threshold:
            group_label = str(tbl.columns[0])
            top_name = str(top_row.iloc[0])
            anomalies.append(
                BusinessAnomaly(
                    category="Concentration Risk",
                    severity="High" if share >= 60.0 else "Medium",
                    title=f"High concentration in {top_name} ({title})",
                    description=f"'{top_name}' accounts for {share:.1f}% of the recorded total in '{title}', indicating heavy reliance on a single {group_label.lower()}.",
                    evidence=f"Top {group_label} '{top_name}': {format_number(float(top_row['sum']))} ({share:.1f}% share).",
                    recommendation=f"Assess diversification opportunities across other {group_label.lower()} values to reduce concentration exposure.",
                )
            )

    sev_rank = {"High": 0, "Medium": 1, "Low": 2}
    anomalies.sort(key=lambda a: sev_rank.get(a.severity, 3))
    return anomalies


def anomalies_to_dataframe(anomalies: list[BusinessAnomaly]) -> pd.DataFrame:
    """Convert BusinessAnomaly items into a clean display DataFrame."""
    if not anomalies:
        return pd.DataFrame(columns=["severity", "category", "title", "evidence", "recommendation"])
    return pd.DataFrame(
        [
            {
                "severity": a.severity,
                "category": a.category,
                "title": a.title,
                "evidence": a.evidence,
                "recommendation": a.recommendation,
            }
            for a in anomalies
        ]
    )
