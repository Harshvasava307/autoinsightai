"""Aggregation, grouped analysis, and time-trend engine for Phase 3."""

from __future__ import annotations

import pandas as pd

from engines._utils import (
    datetime_series,
    format_number,
    identify_columns,
    numeric_series,
    safe_float,
)

OVERALL_COLUMNS = ["column", "semantic_role", "count", "sum", "mean", "min", "max"]
VALID_AGGS = {"sum", "mean", "count", "min", "max"}


def aggregate_numeric(
    df: pd.DataFrame,
    columns: list[str] | None = None,
    schema: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Compute overall sum, average, count, min, and max for numeric measure columns."""
    if df.empty or len(df.columns) == 0:
        return pd.DataFrame(columns=OVERALL_COLUMNS)

    col_info = identify_columns(df, schema)
    role_map = col_info["role_map"]
    target_cols = columns if columns is not None else col_info["measure_cols"]

    rows = []
    for col in target_cols:
        if col not in df.columns:
            continue
        clean = numeric_series(df[col]).dropna()
        if clean.empty:
            continue
        rows.append(
            {
                "column": str(col),
                "semantic_role": role_map.get(str(col), "unknown"),
                "count": int(len(clean)),
                "sum": safe_float(clean.sum()),
                "mean": safe_float(clean.mean()),
                "min": safe_float(clean.min()),
                "max": safe_float(clean.max()),
            }
        )
    return pd.DataFrame(rows, columns=OVERALL_COLUMNS)


def group_aggregate(
    df: pd.DataFrame,
    group_by: str,
    metric: str,
    agg: str = "sum",
    top_n: int | None = None,
    ascending: bool = False,
) -> pd.DataFrame:
    """Group df by `group_by` and aggregate numeric `metric` with sum/mean/count/min/max."""
    if group_by not in df.columns or metric not in df.columns:
        raise ValueError(f"Columns '{group_by}' and '{metric}' must exist in dataset.")
    if agg not in VALID_AGGS:
        raise ValueError(f"Unsupported aggregation '{agg}'. Choose from {sorted(VALID_AGGS)}.")

    work = pd.DataFrame(
        {
            group_by: df[group_by].astype("object"),
            "__metric__": numeric_series(df[metric]),
        }
    ).dropna(subset=[group_by, "__metric__"])

    if work.empty:
        return pd.DataFrame(columns=[str(group_by), "count", "sum", "mean", "min", "max", "share_pct"])

    grouped = (
        work.groupby(group_by, dropna=True)["__metric__"]
        .agg(count="count", sum="sum", mean="mean", min="min", max="max")
        .reset_index()
    )
    grouped = grouped.rename(columns={group_by: str(group_by)})

    total_sum = float(grouped["sum"].sum())
    if total_sum != 0.0:
        grouped["share_pct"] = (grouped["sum"] / total_sum * 100.0).round(2)
    else:
        grouped["share_pct"] = 0.0

    for col in ("sum", "mean", "min", "max"):
        grouped[col] = grouped[col].round(4)
    grouped["count"] = grouped["count"].astype(int)

    grouped = grouped.sort_values(by=agg, ascending=ascending).reset_index(drop=True)
    if top_n is not None and top_n > 0:
        grouped = grouped.head(top_n).reset_index(drop=True)
    return grouped


def monthly_trend(
    df: pd.DataFrame,
    date_col: str,
    metric_col: str,
    agg: str = "sum",
) -> pd.DataFrame:
    """Aggregate a numeric measure by calendar month (YYYY-MM)."""
    if date_col not in df.columns or metric_col not in df.columns:
        raise ValueError(f"Columns '{date_col}' and '{metric_col}' must exist in dataset.")
    if agg not in VALID_AGGS:
        raise ValueError(f"Unsupported aggregation '{agg}'. Choose from {sorted(VALID_AGGS)}.")

    dates = datetime_series(df[date_col])
    metrics = numeric_series(df[metric_col])
    work = pd.DataFrame({"__date__": dates, "__metric__": metrics}).dropna()
    if work.empty:
        return pd.DataFrame(
            columns=["period", "count", "sum", "mean", "min", "max", "period_change_pct"]
        )

    work["period_sort"] = work["__date__"].dt.to_period("M")
    grouped = (
        work.groupby("period_sort")["__metric__"]
        .agg(count="count", sum="sum", mean="mean", min="min", max="max")
        .reset_index()
        .sort_values("period_sort")
        .reset_index(drop=True)
    )
    grouped["period"] = grouped["period_sort"].astype(str)
    for col in ("sum", "mean", "min", "max"):
        grouped[col] = grouped[col].round(4)
    grouped["count"] = grouped["count"].astype(int)

    base = grouped[agg].astype(float)
    pct_change = base.pct_change() * 100.0
    pct_change = pct_change.where(base.shift(1) != 0, float("nan"))
    grouped["period_change_pct"] = pct_change.round(2)

    return grouped[["period", "count", "sum", "mean", "min", "max", "period_change_pct"]]


def run_aggregations(
    df: pd.DataFrame,
    schema: pd.DataFrame | None = None,
    max_groups: int = 8,
    top_n: int = 15,
) -> dict:
    """Automatically produce overall summaries, business-oriented grouped tables, and monthly trends."""
    col_info = identify_columns(df, schema)
    role_map = col_info["role_map"]
    overall = aggregate_numeric(df, col_info["measure_cols"], schema)

    grouped_tables: dict[str, pd.DataFrame] = {}
    time_trends: dict[str, pd.DataFrame] = {}
    insights: list[str] = []

    if df.empty or not col_info["measure_cols"]:
        return {
            "overall": overall,
            "grouped": grouped_tables,
            "time_trends": time_trends,
            "insights": insights,
        }

    # Plan high-value (group_col, metric_col, agg, label) analyses first.
    planned_pairs: list[tuple[str, str, str, str]] = []
    seen: set[tuple[str, str, str]] = set()

    def _add_plan(group_col, metric_col, agg, label):
        key = (str(group_col), str(metric_col), agg)
        if key not in seen and group_col in df.columns and metric_col in df.columns:
            seen.add(key)
            planned_pairs.append((group_col, metric_col, agg, label))

    # 1. Revenue / Sales by location, category, and entity.
    for metric in col_info["revenue_cols"][:2]:
        for g in (col_info["location_cols"] + col_info["category_cols"] + col_info["entity_role_cols"])[:3]:
            _add_plan(g, metric, "sum", f"Total {metric} by {g}")

    # 2. Average Price by category, entity, and location.
    for metric in col_info["price_cols"][:2]:
        for g in (col_info["category_cols"] + col_info["entity_role_cols"] + col_info["location_cols"])[:3]:
            _add_plan(g, metric, "mean", f"Average {metric} by {g}")

    # 3. Highest-selling entities / categories by Quantity.
    for metric in col_info["quantity_cols"][:2]:
        for g in (col_info["entity_role_cols"] + col_info["category_cols"] + col_info["location_cols"])[:2]:
            _add_plan(g, metric, "sum", f"Top {g} by {metric}")

    # 4. General fallback: top groupable columns × top numeric measures.
    if len(planned_pairs) < max_groups:
        for g in col_info["groupable_cols"][:4]:
            for metric in col_info["measure_cols"][:3]:
                agg = "mean" if role_map.get(str(metric)) == "price" else "sum"
                verb = "Average" if agg == "mean" else "Total"
                _add_plan(g, metric, agg, f"{verb} {metric} by {g}")
                if len(planned_pairs) >= max_groups:
                    break
            if len(planned_pairs) >= max_groups:
                break

    for group_col, metric_col, agg, label in planned_pairs[:max_groups]:
        table = group_aggregate(df, group_col, metric_col, agg=agg, top_n=top_n)
        if not table.empty:
            grouped_tables[label] = table
            top_row = table.iloc[0]
            if agg == "sum":
                insights.append(
                    f"{label}: top is '{top_row[str(group_col)]}' with {format_number(top_row['sum'])} "
                    f"({top_row['share_pct']:.1f}% of total)."
                )
            else:
                insights.append(
                    f"{label}: highest is '{top_row[str(group_col)]}' at {format_number(top_row['mean'])} "
                    f"(n={int(top_row['count'])})."
                )

    # Monthly trends for top date × measure pairs.
    trend_metrics = (
        col_info["revenue_cols"] + col_info["quantity_cols"] + col_info["price_cols"] + col_info["measure_cols"]
    )
    dedup_metrics = list(dict.fromkeys(trend_metrics))[:2]
    for date_col in col_info["datetime_cols"][:1]:
        for metric_col in dedup_metrics:
            agg = "mean" if role_map.get(str(metric_col)) == "price" else "sum"
            verb = "Average" if agg == "mean" else "Total"
            title = f"Monthly {verb} {metric_col} ({date_col})"
            trend_df = monthly_trend(df, date_col, metric_col, agg=agg)
            if not trend_df.empty:
                time_trends[title] = trend_df
                if len(trend_df) >= 2:
                    first_val = float(trend_df.iloc[0][agg])
                    last_val = float(trend_df.iloc[-1][agg])
                    if first_val != 0:
                        delta = (last_val - first_val) / abs(first_val) * 100.0
                        direction = "up" if delta >= 0 else "down"
                        insights.append(
                            f"{title}: {direction} {abs(delta):.1f}% from "
                            f"{trend_df.iloc[0]['period']} to {trend_df.iloc[-1]['period']}."
                        )

    return {
        "overall": overall,
        "grouped": grouped_tables,
        "time_trends": time_trends,
        "insights": insights,
    }
