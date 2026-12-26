"""Grounded natural-language Q&A engine over uploaded datasets."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
import pandas as pd

from engines._utils import format_number, numeric_series
from engines.aggregation_engine import group_aggregate, monthly_trend
from engines.analysis_engine import AnalysisResult, run_full_analysis
from engines.insights_engine import generate_insights


@dataclass
class QAResponse:
    """Grounded answer produced from real DataFrame computations."""

    question: str
    answer: str
    evidence_note: str
    table: pd.DataFrame | None = None
    grounded: bool = True
    suggested_questions: list[str] = field(default_factory=list)


def suggest_questions(df: pd.DataFrame, analysis_result: AnalysisResult | None = None) -> list[str]:
    """Generate tailored natural-language question suggestions based on dataset columns."""
    if df.empty or len(df.columns) == 0:
        return []
    result = analysis_result if analysis_result is not None else run_full_analysis(df)
    ci = result.column_groups
    measures = ci["measure_cols"]
    groups = ci["entity_cols"] or ci["groupable_cols"]
    dates = ci["datetime_cols"]

    suggestions = []
    if measures and groups:
        suggestions.append(f"Which {groups[0]} has the highest {measures[0]}?")
        if len(groups) >= 2:
            suggestions.append(f"Top 5 {groups[1]} by {measures[0]}")
        avg_m = (ci["price_cols"] or measures)[0]
        suggestions.append(f"Average {avg_m} by {groups[0]}")
    if dates and measures:
        suggestions.append(f"Show monthly {measures[0]} trend")
    if len(measures) >= 2:
        suggestions.append(f"Correlation between {measures[0]} and {measures[1]}")
    if measures:
        suggestions.append(f"Are there any unusual {measures[0]} values?")
    suggestions.append("Which columns have missing values?")
    suggestions.append("Summarize this dataset")
    return suggestions[:7]


def _match_column(query_lower: str, candidates: list, prefer_longest: bool = True):
    """Find a column name mentioned inside the natural-language question."""
    ordered = sorted(candidates, key=lambda c: len(str(c)), reverse=prefer_longest)
    for col in ordered:
        col_norm = str(col).lower().replace("_", " ").replace("-", " ")
        tokens = [t for t in col_norm.split() if len(t) >= 2]
        if col_norm in query_lower:
            return col
        # Match word-boundary singular/plural approximations (e.g. 'product' vs 'products').
        for tok in tokens:
            if re.search(rf"\b{re.escape(tok)}s?\b", query_lower):
                return col
    return None


def _extract_top_n(query_lower: str, default: int = 5) -> int:
    m = re.search(r"\b(?:top|bottom|highest|lowest|best|worst)\s+(\d{1,2})\b", query_lower)
    if m:
        return max(1, min(int(m.group(1)), 50))
    return default


def answer_question(
    question: str,
    df: pd.DataFrame,
    dataset_name: str = "Dataset",
    analysis_result: AnalysisResult | None = None,
    ml_experiment=None,
) -> QAResponse:
    """Answer a plain-English question using verified pandas/Phase 3/Phase 5 calculations."""
    q = (question or "").strip()
    q_low = q.lower()
    result = analysis_result if analysis_result is not None else run_full_analysis(df, dataset_name=dataset_name)
    suggestions = suggest_questions(df, result)

    if not q:
        return QAResponse(
            question=q,
            answer="Enter a question about the dataset to get an evidence-grounded answer.",
            evidence_note="No question provided.",
            grounded=False,
            suggested_questions=suggestions,
        )
    if df.empty:
        return QAResponse(
            question=q,
            answer="The dataset is empty, so there are no records to analyze.",
            evidence_note="0 rows available.",
            grounded=False,
            suggested_questions=[],
        )

    ci = result.column_groups
    measures = ci["measure_cols"] or ci["numeric_cols"]
    groups = ci["entity_cols"] or ci["groupable_cols"]
    dates = ci["datetime_cols"]

    # 1. Summary / overview questions.
    if any(k in q_low for k in ("summarize", "summary", "overview", "key insight", "recommend", "takeaway")):
        briefing = generate_insights(df, dataset_name=dataset_name, analysis_result=result, ml_experiment=ml_experiment)
        top_recs = "\n".join(f"• {r}" for r in briefing.top_recommendations[:3])
        return QAResponse(
            question=q,
            answer=f"{briefing.executive_summary}\n\nTop recommendations:\n{top_recs}",
            evidence_note=f"Grounded in {len(briefing.insights)} computed insight(s) and {len(briefing.anomalies)} anomaly check(s).",
            table=briefing.to_dataframe().head(8),
            grounded=True,
            suggested_questions=suggestions,
        )

    # 2. Missing values / duplicates / data quality.
    if any(k in q_low for k in ("missing", "null", "blank", "empty", "duplicate", "quality")):
        dup_cnt = int(df.duplicated().sum())
        miss_rows = [
            {
                "column": str(c),
                "missing": int(df[c].isna().sum()),
                "missing_pct": round(float(df[c].isna().mean() * 100.0), 2),
            }
            for c in df.columns
        ]
        miss_df = pd.DataFrame(miss_rows).sort_values("missing", ascending=False).reset_index(drop=True)
        affected = miss_df[miss_df["missing"] > 0]
        if affected.empty and dup_cnt == 0:
            ans = f"No missing values or duplicate rows were found across {len(df):,} rows and {len(df.columns):,} columns."
        else:
            top_line = (
                f"Most missing column: '{affected.iloc[0]['column']}' ({int(affected.iloc[0]['missing']):,} missing, {affected.iloc[0]['missing_pct']:.1f}%)."
                if not affected.empty
                else "No missing values detected."
            )
            ans = f"{top_line} Duplicate rows detected: {dup_cnt:,}."
        return QAResponse(
            question=q,
            answer=ans,
            evidence_note=f"Checked {len(df):,} rows × {len(df.columns):,} columns.",
            table=miss_df,
            grounded=True,
            suggested_questions=suggestions,
        )

    # 3. Row/column counts.
    if re.search(r"\bhow many\s+(rows|records|entries|columns|fields)\b", q_low):
        return QAResponse(
            question=q,
            answer=f"'{dataset_name}' contains {len(df):,} rows and {len(df.columns):,} columns.",
            evidence_note="Direct DataFrame dimensions.",
            grounded=True,
            suggested_questions=suggestions,
        )

    # 4. Outliers / unusual observations.
    if any(k in q_low for k in ("outlier", "unusual", "anomal", "extreme", "spike", "weird")):
        obs = result.outliers.get("observations", pd.DataFrame())
        matched_m = _match_column(q_low, measures)
        if matched_m and not obs.empty:
            sub = obs[obs["column"] == str(matched_m)]
            if sub.empty:
                return QAResponse(
                    question=q,
                    answer=f"No IQR or Z-score outliers were detected in '{matched_m}'.",
                    evidence_note=f"Checked column '{matched_m}' with IQR (1.5×) and Z-score (|z| > 3.0).",
                    table=result.outliers.get("summary"),
                    grounded=True,
                    suggested_questions=suggestions,
                )
            vals = ", ".join(f"{format_number(float(v))}" for v in sub["value"].head(3))
            return QAResponse(
                question=q,
                answer=f"Found {len(sub)} flagged unusual observation record(s) in '{matched_m}' (examples: {vals}).",
                evidence_note="Grounded in IQR (1.5×) and Z-score (|z| > 3.0) checks.",
                table=sub.head(20),
                grounded=True,
                suggested_questions=suggestions,
            )
        summary = result.outliers.get("summary", pd.DataFrame())
        total_iqr = int(summary["iqr_outliers"].sum()) if not summary.empty else 0
        return QAResponse(
            question=q,
            answer=(
                f"Detected {total_iqr} IQR outlier(s) across numeric measures."
                if total_iqr
                else "No statistical outliers were detected across numeric measures."
            ),
            evidence_note="Grounded in Phase 3 IQR and Z-score outlier analysis.",
            table=obs.head(20) if not obs.empty else summary,
            grounded=True,
            suggested_questions=suggestions,
        )

    # 5. Correlation / relationship between two numeric columns.
    if any(k in q_low for k in ("correlat", "relationship between", "related to", "associate")):
        pairs = result.correlations.get("pairs", pd.DataFrame())
        if pairs.empty:
            return QAResponse(
                question=q,
                answer="At least two numeric measure columns are required to compute correlations.",
                evidence_note="Insufficient numeric measures.",
                grounded=False,
                suggested_questions=suggestions,
            )
        mentioned = [m for m in measures if _match_column(q_low, [m]) is not None]
        if len(mentioned) >= 2:
            c1, c2 = str(mentioned[0]), str(mentioned[1])
            row_df = pairs[
                ((pairs["variable_1"] == c1) & (pairs["variable_2"] == c2))
                | ((pairs["variable_1"] == c2) & (pairs["variable_2"] == c1))
            ]
            if not row_df.empty:
                r = row_df.iloc[0]
                return QAResponse(
                    question=q,
                    answer=(
                        f"{r['variable_1']} and {r['variable_2']} show a {str(r['strength']).lower()} "
                        f"{str(r['direction']).lower()} correlation (Pearson r={r['pearson_r']}, "
                        f"Spearman rho={r['spearman_rho']}, p={r['pearson_p']}). "
                        "Correlation does not imply causation."
                    ),
                    evidence_note=f"Computed on n={int(r['n_observations'])} paired non-null rows.",
                    table=row_df,
                    grounded=True,
                    suggested_questions=suggestions,
                )
        top_r = pairs.iloc[0]
        return QAResponse(
            question=q,
            answer=(
                f"Strongest measured correlation is between {top_r['variable_1']} and {top_r['variable_2']} "
                f"(Pearson r={top_r['pearson_r']}, Spearman rho={top_r['spearman_rho']}). "
                "Note: correlation does not imply causation."
            ),
            evidence_note="Ranked by |Pearson r| across numeric measure pairs.",
            table=pairs.head(10),
            grounded=True,
            suggested_questions=suggestions,
        )

    # 6. ML / feature importance / driver questions.
    if any(k in q_low for k in ("drive", "important", "model", "predict", "best model", "accuracy", "r2")):
        if ml_experiment is None:
            return QAResponse(
                question=q,
                answer="No ML experiment has been run yet. Open the 'ML Studio' tab and run an experiment to answer model and driver questions.",
                evidence_note="ML experiment result not available.",
                grounded=False,
                suggested_questions=suggestions,
            )
        fi = ml_experiment.feature_importance
        top_feat = (
            f" Top variable: '{fi.iloc[0]['feature']}' ({fi.iloc[0]['importance_pct']:.1f}%)."
            if not fi.empty
            else ""
        )
        metrics_txt = ", ".join(f"{k}={v}" for k, v in ml_experiment.metrics.items())
        return QAResponse(
            question=q,
            answer=(
                f"Best validated model for {ml_experiment.task_type} "
                f"('{ml_experiment.target or 'clusters'}'): {ml_experiment.best_model_name} "
                f"({metrics_txt}).{top_feat} Feature importance reflects association, not causation."
            ),
            evidence_note=f"Validation split: {ml_experiment.n_train} train / {ml_experiment.n_test} test.",
            table=fi if not fi.empty else ml_experiment.leaderboard,
            grounded=True,
            suggested_questions=suggestions,
        )

    # 7. Monthly trend / increase / decrease questions.
    if any(k in q_low for k in ("trend", "monthly", "over time", "by month", "increase", "decrease", "growth")):
        if not dates or not measures:
            return QAResponse(
                question=q,
                answer="Time-trend analysis requires both a date column and a numeric measure column.",
                evidence_note="No suitable date + numeric pair found.",
                grounded=False,
                suggested_questions=suggestions,
            )
        metric = _match_column(q_low, measures) or measures[0]
        agg = "mean" if any(k in q_low for k in ("average", "avg", "mean")) else "sum"
        trend = monthly_trend(df, dates[0], metric, agg=agg)
        if trend.empty:
            return QAResponse(
                question=q,
                answer=f"No valid dated records were available to build a monthly trend for '{metric}'.",
                evidence_note=f"Date column: {dates[0]}.",
                grounded=False,
                suggested_questions=suggestions,
            )
        first_p, first_v = trend.iloc[0]["period"], float(trend.iloc[0][agg])
        last_p, last_v = trend.iloc[-1]["period"], float(trend.iloc[-1][agg])
        delta_txt = ""
        if len(trend) >= 2 and first_v != 0:
            pct = (last_v - first_v) / abs(first_v) * 100.0
            delta_txt = f" ({'up' if pct >= 0 else 'down'} {abs(pct):.1f}%)"
        return QAResponse(
            question=q,
            answer=f"Monthly {agg} of '{metric}' runs from {first_p} ({format_number(first_v)}) to {last_p} ({format_number(last_v)}){delta_txt}.",
            evidence_note=f"Grouped '{metric}' by calendar month using '{dates[0]}'.",
            table=trend,
            grounded=True,
            suggested_questions=suggestions,
        )

    # 8. Grouped aggregation ("which X has highest Y", "top 5 products by sales", "average price by category").
    metric = _match_column(q_low, measures) or (measures[0] if measures else None)
    group_col = _match_column(q_low, groups)
    if metric and group_col and group_col != metric:
        agg = "mean" if any(k in q_low for k in ("average", "avg", "mean")) else (
            "count" if any(k in q_low for k in ("count", "number of")) else (
                "min" if "minimum" in q_low else (
                    "max" if "maximum" in q_low else "sum"
                )
            )
        )
        ascending = any(k in q_low for k in ("lowest", "least", "smallest", "bottom", "worst", "minimum"))
        top_n = _extract_top_n(q_low, default=10)
        tbl = group_aggregate(df, group_col, metric, agg=agg, top_n=top_n, ascending=ascending)
        if not tbl.empty:
            lead = tbl.iloc[0]
            rank_word = "lowest" if ascending else "highest"
            val = float(lead[agg])
            extra = f" ({lead['share_pct']:.1f}% of total)" if agg == "sum" else f" (n={int(lead['count'])})"
            return QAResponse(
                question=q,
                answer=(
                    f"'{lead[str(group_col)]}' has the {rank_word} {agg} of '{metric}': "
                    f"{format_number(val)}{extra}."
                ),
                evidence_note=f"Grouped {len(df):,} rows by '{group_col}' and ranked by {agg}('{metric}').",
                table=tbl,
                grounded=True,
                suggested_questions=suggestions,
            )

    # 9. Single overall metric question ("total sales", "average price", "min/max").
    if metric and any(k in q_low for k in ("total", "sum", "average", "avg", "mean", "median", "min", "max")):
        vals = numeric_series(df[metric]).dropna()
        if not vals.empty:
            if "median" in q_low:
                stat_name, val = "median", float(vals.median())
            elif any(k in q_low for k in ("average", "avg", "mean")):
                stat_name, val = "average", float(vals.mean())
            elif "min" in q_low:
                stat_name, val = "minimum", float(vals.min())
            elif "max" in q_low:
                stat_name, val = "maximum", float(vals.max())
            else:
                stat_name, val = "total", float(vals.sum())
            return QAResponse(
                question=q,
                answer=f"The {stat_name} '{metric}' across {len(vals):,} valid record(s) is {format_number(val)}.",
                evidence_note=f"Computed directly from column '{metric}'.",
                grounded=True,
                suggested_questions=suggestions,
            )

    # Honest fallback when the question isn't answerable from the dataset.
    return QAResponse(
        question=q,
        answer=(
            "I could not map that question cleanly to the dataset's columns and analytical operations. "
            "Try asking one of the grounded suggestions below."
        ),
        evidence_note="Unsupported or ambiguous query — no answer fabricated.",
        grounded=False,
        suggested_questions=suggestions,
    )
