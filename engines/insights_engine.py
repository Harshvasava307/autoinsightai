"""Phase 7 evidence-grounded AI insights, explanations, and recommendations engine."""

from __future__ import annotations

from dataclasses import dataclass, field
import pandas as pd

from engines._utils import format_number
from engines.analysis_engine import AnalysisResult, run_full_analysis
from engines.anomaly_engine import BusinessAnomaly, detect_business_anomalies


@dataclass
class Insight:
    """A single evidence-grounded business insight with explanation and recommendation."""

    title: str
    category: str
    priority: str  # "Critical" | "High" | "Medium" | "Low"
    score: int  # 0-100 prioritization score
    summary: str
    explanation: str
    recommendation: str
    evidence: str


@dataclass
class InsightBriefing:
    """Complete prioritized insight briefing grounded in Phase 3/5 analysis outputs."""

    dataset_name: str
    executive_summary: str
    insights: list[Insight]
    anomalies: list[BusinessAnomaly]
    top_recommendations: list[str]
    caveats: list[str] = field(default_factory=list)

    def to_dataframe(self) -> pd.DataFrame:
        if not self.insights:
            return pd.DataFrame(columns=["priority", "score", "category", "title", "summary"])
        return pd.DataFrame(
            [
                {
                    "priority": ins.priority,
                    "score": ins.score,
                    "category": ins.category,
                    "title": ins.title,
                    "summary": ins.summary,
                }
                for ins in self.insights
            ]
        )

    def to_text(self) -> str:
        lines = [
            f"AI INSIGHTS & RECOMMENDATIONS: {self.dataset_name}",
            "=" * 72,
            "",
            "EXECUTIVE SUMMARY",
            "-" * 72,
            self.executive_summary,
            "",
            "TOP PRIORITIZED INSIGHTS",
            "-" * 72,
        ]
        for ins in self.insights[:8]:
            lines.extend(
                [
                    f"[{ins.priority.upper()} · {ins.score}] {ins.title} ({ins.category})",
                    f"  Finding: {ins.explanation}",
                    f"  Evidence: {ins.evidence}",
                    f"  Action: {ins.recommendation}",
                    "",
                ]
            )
        if self.caveats:
            lines.extend(["GROUNDING & INTERPRETATION CAVEATS", "-" * 72])
            for c in self.caveats:
                lines.append(f"  ! {c}")
        return "\n".join(lines)


def _priority_label(score: int) -> str:
    if score >= 85:
        return "Critical"
    if score >= 68:
        return "High"
    if score >= 45:
        return "Medium"
    return "Low"


def generate_insights(
    df: pd.DataFrame,
    dataset_name: str = "Dataset",
    analysis_result: AnalysisResult | None = None,
    ml_experiment=None,
) -> InsightBriefing:
    """Translate statistical, anomaly, trend, and ML findings into prioritized business language."""
    result = analysis_result if analysis_result is not None else run_full_analysis(df, dataset_name=dataset_name)
    anomalies = detect_business_anomalies(df, analysis_result=result)
    insights: list[Insight] = []

    caveats = [
        "All conclusions are grounded directly in computed dataset metrics; no external assumptions or fabricated figures are used.",
        "Correlation and feature importance indicate statistical association, not causation.",
    ]
    caveats.extend(result.warnings)

    if df.empty:
        return InsightBriefing(
            dataset_name=dataset_name,
            executive_summary=f"The '{dataset_name}' dataset contains no records, so no statistical insights could be generated.",
            insights=[],
            anomalies=[],
            top_recommendations=["Import a non-empty CSV or Excel dataset to generate insights."],
            caveats=caveats,
        )

    # 1. Business performance & top/bottom drivers (grouped aggregations).
    for title, tbl in list(result.aggregations.get("grouped", {}).items())[:6]:
        if tbl.empty or len(tbl.columns) < 2:
            continue
        dim_col = str(tbl.columns[0])
        top = tbl.iloc[0]
        top_name = str(top.iloc[0])
        is_avg = title.lower().startswith("average")

        if is_avg and "mean" in tbl.columns:
            top_val = float(top["mean"])
            bottom = tbl.iloc[-1]
            bot_name = str(bottom.iloc[0])
            bot_val = float(bottom["mean"])
            spread_txt = (
                f" That is {top_val / bot_val:.1f}× higher than '{bot_name}' ({format_number(bot_val)})."
                if len(tbl) >= 2 and bot_val > 0
                else ""
            )
            score = 72 if len(tbl) >= 2 else 55
            insights.append(
                Insight(
                    title=f"'{top_name}' leads in {title}",
                    category="Performance",
                    priority=_priority_label(score),
                    score=score,
                    summary=f"Highest average is '{top_name}' at {format_number(top_val)}.",
                    explanation=(
                        f"Across recorded groups, '{top_name}' posts the highest average in '{title}' "
                        f"({format_number(top_val)}, n={int(top['count'])}).{spread_txt}"
                    ),
                    recommendation=(
                        f"Compare volume, pricing mix, and customer segments between '{top_name}' and lower-average "
                        f"{dim_col.lower()} groups before adjusting pricing strategy."
                    ),
                    evidence=f"Top {dim_col}: {top_name} (mean={format_number(top_val)}, n={int(top['count'])}); lowest: {bot_name} ({format_number(bot_val)}).",
                )
            )
        elif "sum" in tbl.columns and "share_pct" in tbl.columns:
            top_val = float(top["sum"])
            share = float(top["share_pct"])
            score = min(92, 60 + int(share * 0.55))
            insights.append(
                Insight(
                    title=f"'{top_name}' drives {share:.1f}% of {title}",
                    category="Performance",
                    priority=_priority_label(score),
                    score=score,
                    summary=f"'{top_name}' contributes the largest share ({share:.1f}%).",
                    explanation=(
                        f"{top_name} contributes the largest share of recorded values in '{title}' "
                        f"at {format_number(top_val)} ({share:.1f}% of total)."
                    ),
                    recommendation=(
                        f"Consider examining product-level demand and monthly trends within '{top_name}' "
                        f"to identify the specific drivers of this performance and test whether they replicate elsewhere."
                    ),
                    evidence=f"Top {dim_col}: {top_name} = {format_number(top_val)} ({share:.1f}% of total across {len(tbl)} groups shown).",
                )
            )

    # 2. Significant increases or decreases across time trends.
    for title, trend_df in result.aggregations.get("time_trends", {}).items():
        if trend_df.empty or len(trend_df) < 2:
            continue
        val_col = "mean" if "average" in title.lower() else "sum"
        first_p, first_v = str(trend_df.iloc[0]["period"]), float(trend_df.iloc[0][val_col])
        last_p, last_v = str(trend_df.iloc[-1]["period"]), float(trend_df.iloc[-1][val_col])
        if first_v == 0:
            continue
        delta_pct = (last_v - first_v) / abs(first_v) * 100.0
        direction = "increased" if delta_pct > 0 else ("decreased" if delta_pct < 0 else "remained flat")
        score = min(90, 50 + int(min(abs(delta_pct), 80) * 0.48))
        if abs(delta_pct) < 5:
            rec = "Performance appears relatively stable across months; monitor for emerging seasonality."
        elif delta_pct > 0:
            rec = f"Review operational capacity, inventory, and demand drivers behind the {delta_pct:.1f}% rise to sustain momentum."
        else:
            rec = f"Investigate pricing, demand, stock availability, or external factors contributing to the {abs(delta_pct):.1f}% decline."

        insights.append(
            Insight(
                title=f"{title}: {direction} {abs(delta_pct):.1f}%",
                category="Trend",
                priority=_priority_label(score),
                score=score,
                summary=f"{first_p} ({format_number(first_v)}) → {last_p} ({format_number(last_v)}).",
                explanation=(
                    f"Between {first_p} and {last_p}, {title} {direction} by {abs(delta_pct):.1f}%, "
                    f"moving from {format_number(first_v)} to {format_number(last_v)}."
                ),
                recommendation=rec,
                evidence=f"Monthly comparison ({len(trend_df)} periods): {first_p}={format_number(first_v)}, {last_p}={format_number(last_v)}, change={delta_pct:+.1f}%.",
            )
        )

    # 3. Statistical findings (skewness & dispersion / mean vs. median gap).
    stats_df = result.statistics
    if not stats_df.empty:
        for _, row in stats_df.iterrows():
            col = str(row["column"])
            skew = row.get("skewness")
            mean = row.get("mean")
            median = row.get("median")
            cv = row.get("coeff_of_variation_pct")
            if skew is not None and pd.notna(skew) and abs(float(skew)) >= 1.0:
                side = "right-skewed (high extreme values pull the average up)" if float(skew) > 0 else "left-skewed (low extreme values pull the average down)"
                score = 66 if abs(float(skew)) >= 2.0 else 52
                insights.append(
                    Insight(
                        title=f"'{col}' distribution is strongly skewed",
                        category="Distribution",
                        priority=_priority_label(score),
                        score=score,
                        summary=f"Skewness={float(skew):.2f}; median ({format_number(median)}) differs from mean ({format_number(mean)}).",
                        explanation=(
                            f"The distribution of '{col}' is {side} with skewness {float(skew):.2f}. "
                            f"Because the average ({format_number(mean)}) is pulled away from the median ({format_number(median)}), "
                            f"the median is a better representation of a typical record."
                        ),
                        recommendation=f"Report both median and IQR alongside averages for '{col}', and segment extreme records separately.",
                        evidence=f"skewness={float(skew):.3f}, mean={format_number(mean)}, median={format_number(median)}, CV={cv}%.",
                    )
                )
            elif cv is not None and pd.notna(cv) and float(cv) >= 75.0:
                insights.append(
                    Insight(
                        title=f"High variability in '{col}'",
                        category="Distribution",
                        priority="Medium",
                        score=50,
                        summary=f"Coefficient of variation is {float(cv):.1f}%.",
                        explanation=f"'{col}' varies widely relative to its average (CV = {float(cv):.1f}%), suggesting distinct sub-groups or inconsistent pricing/volumes.",
                        recommendation=f"Break down '{col}' by category or region to understand what drives the wide spread.",
                        evidence=f"mean={format_number(mean)}, std_dev={format_number(row.get('std_dev'))}, CV={float(cv):.1f}%.",
                    )
                )

    # 4. Strong correlations (explicitly noting association ≠ causation).
    pairs_df = result.correlations.get("pairs")
    if pairs_df is not None and not pairs_df.empty:
        for _, row in pairs_df.head(3).iterrows():
            r_val = row.get("pearson_r")
            if r_val is None or pd.isna(r_val) or abs(float(r_val)) < 0.50:
                continue
            p_val = row.get("pearson_p")
            v1, v2 = str(row["variable_1"]), str(row["variable_2"])
            strength = str(row["strength"])
            direction = str(row["direction"]).lower()
            p_txt = f", p={float(p_val):.4f}" if p_val is not None and pd.notna(p_val) else ""
            score = min(84, 52 + int(abs(float(r_val)) * 32))
            insights.append(
                Insight(
                    title=f"{strength} {direction} link: {v1} & {v2}",
                    category="Correlation",
                    priority=_priority_label(score),
                    score=score,
                    summary=f"Pearson r={float(r_val):.3f}{p_txt}.",
                    explanation=(
                        f"{v1} and {v2} move together in a {strength.lower()} {direction} association (r={float(r_val):.3f}{p_txt}). "
                        f"Note: correlation measures co-movement and does not prove that changing {v1} causes {v2} to change."
                    ),
                    recommendation=f"Use domain review or controlled testing before assuming a causal lever between {v1} and {v2}.",
                    evidence=f"pearson_r={float(r_val):.3f}, spearman_rho={row.get('spearman_rho')}, n={int(row['n_observations'])}{p_txt}.",
                )
            )

    # 5. Business anomalies (value outliers, period spikes/drops, concentration, data quality).
    for anom in anomalies[:6]:
        score = 86 if anom.severity == "High" else (64 if anom.severity == "Medium" else 42)
        insights.append(
            Insight(
                title=anom.title,
                category="Anomaly" if anom.category != "Data Quality" else "Data Quality",
                priority=_priority_label(score),
                score=score,
                summary=anom.description[:110],
                explanation=anom.description,
                recommendation=anom.recommendation,
                evidence=anom.evidence,
            )
        )

    # 6. Predictive ML findings (if an experiment was executed).
    if ml_experiment is not None:
        top_feat_txt = ""
        if not ml_experiment.feature_importance.empty:
            top_f = ml_experiment.feature_importance.iloc[0]
            top_feat_txt = f" The most influential variable is '{top_f['feature']}' ({top_f['importance_pct']:.1f}% share of model importance)."
        metrics_txt = ", ".join(f"{k}={v}" for k, v in ml_experiment.metrics.items())
        insights.append(
            Insight(
                title=f"ML model ready: {ml_experiment.best_model_name}",
                category="Predictive ML",
                priority="High" if ml_experiment.n_test >= 15 else "Medium",
                score=78 if ml_experiment.n_test >= 15 else 58,
                summary=f"{ml_experiment.task_type.title()} validation metrics: {metrics_txt}.",
                explanation=(
                    f"For {ml_experiment.task_type} ({ml_experiment.target or 'unsupervised segmentation'}), "
                    f"{ml_experiment.best_model_name} ranked best on hold-out validation ({metrics_txt}).{top_feat_txt}"
                ),
                recommendation=(
                    "Treat predictions as decision-support estimates and revalidate as new data arrives; "
                    "small hold-out sets can yield optimistic or noisy scores."
                ),
                evidence=f"train={ml_experiment.n_train}, test={ml_experiment.n_test}, cv_folds={ml_experiment.cv_folds}, {metrics_txt}.",
            )
        )

    # Deduplicate by title and sort by descending priority score.
    seen_titles: set[str] = set()
    unique_insights: list[Insight] = []
    for ins in sorted(insights, key=lambda i: i.score, reverse=True):
        if ins.title not in seen_titles:
            seen_titles.add(ins.title)
            unique_insights.append(ins)

    top_recs = list(dict.fromkeys(ins.recommendation for ins in unique_insights[:5]))

    exec_parts = [
        f"AutoInsight AI analyzed '{dataset_name}' ({len(df):,} rows, {len(df.columns):,} columns) "
        f"and prioritized {len(unique_insights)} evidence-grounded insight(s) "
        f"and {len(anomalies)} unusual pattern(s)."
    ]
    if unique_insights:
        exec_parts.append(f"Top priority: {unique_insights[0].explanation}")
    if len(unique_insights) >= 2:
        exec_parts.append(f"Secondary highlight: {unique_insights[1].explanation}")
    exec_parts.append(
        "All conclusions are derived directly from the dataset's statistical, anomaly, and model outputs; "
        "review business context before making operational decisions."
    )

    return InsightBriefing(
        dataset_name=dataset_name,
        executive_summary=" ".join(exec_parts),
        insights=unique_insights,
        anomalies=anomalies,
        top_recommendations=top_recs,
        caveats=caveats,
    )
