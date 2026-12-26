"""Distribution engine: frequency histograms, percentiles, and categorical counts."""

from __future__ import annotations

import numpy as np
import pandas as pd

from engines._utils import identify_columns, numeric_series, safe_float

PERCENTILE_LEVELS = [1, 5, 10, 25, 50, 75, 90, 95, 99]
PERCENTILE_COLUMNS = ["column"] + [f"p{p}" for p in PERCENTILE_LEVELS]


def numeric_distribution(
    series: pd.Series,
    column_name: str,
    bins: int = 10,
) -> dict:
    """Compute percentile summary and frequency distribution bins for a numeric column."""
    clean = numeric_series(series).dropna()
    if clean.empty:
        return {
            "column": column_name,
            "count": 0,
            "percentiles": {f"p{p}": None for p in PERCENTILE_LEVELS},
            "frequency": pd.DataFrame(
                columns=["bin_label", "lower_bound", "upper_bound", "count", "percentage", "cumulative_pct"]
            ),
        }

    arr = clean.to_numpy(dtype=float)
    pct_values = np.percentile(arr, PERCENTILE_LEVELS)
    percentiles = {
        f"p{level}": safe_float(val) for level, val in zip(PERCENTILE_LEVELS, pct_values)
    }

    min_val, max_val = float(np.min(arr)), float(np.max(arr))
    if min_val == max_val:
        freq_df = pd.DataFrame(
            [
                {
                    "bin_label": f"{min_val:,.2f}",
                    "lower_bound": safe_float(min_val),
                    "upper_bound": safe_float(max_val),
                    "count": int(len(arr)),
                    "percentage": 100.0,
                    "cumulative_pct": 100.0,
                }
            ]
        )
    else:
        effective_bins = max(1, min(bins, int(clean.nunique())))
        counts, edges = np.histogram(arr, bins=effective_bins)
        total = float(len(arr))
        pcts = counts / total * 100.0
        cum_pcts = np.cumsum(pcts)
        rows = []
        for idx, count in enumerate(counts):
            lo, hi = float(edges[idx]), float(edges[idx + 1])
            left_br = "[" if idx == 0 else "("
            rows.append(
                {
                    "bin_label": f"{left_br}{lo:,.2f}, {hi:,.2f}]",
                    "lower_bound": safe_float(lo),
                    "upper_bound": safe_float(hi),
                    "count": int(count),
                    "percentage": round(float(pcts[idx]), 2),
                    "cumulative_pct": round(float(cum_pcts[idx]), 2),
                }
            )
        freq_df = pd.DataFrame(rows)

    return {
        "column": column_name,
        "count": int(len(arr)),
        "percentiles": percentiles,
        "frequency": freq_df,
    }


def categorical_distribution(
    series: pd.Series,
    column_name: str,
    top_n: int = 20,
) -> pd.DataFrame:
    """Compute value counts, percentages, and cumulative percentages for a categorical column."""
    clean = series.dropna().astype(str)
    if clean.empty:
        return pd.DataFrame(columns=["value", "count", "percentage", "cumulative_pct"])

    counts = clean.value_counts()
    total = float(len(clean))
    if len(counts) > top_n:
        top = counts.head(top_n)
        other_count = int(counts.iloc[top_n:].sum())
        rows = [
            {"value": str(val), "count": int(cnt)} for val, cnt in top.items()
        ]
        rows.append({"value": f"<Other ({len(counts) - top_n} values)>", "count": other_count})
        df_out = pd.DataFrame(rows)
    else:
        df_out = pd.DataFrame(
            [{"value": str(val), "count": int(cnt)} for val, cnt in counts.items()]
        )

    df_out["percentage"] = (df_out["count"] / total * 100.0).round(2)
    df_out["cumulative_pct"] = df_out["percentage"].cumsum().clip(upper=100.0).round(2)
    return df_out


def analyze_distributions(
    df: pd.DataFrame,
    schema: pd.DataFrame | None = None,
    bins: int = 10,
    top_n: int = 20,
) -> dict:
    """Run numeric and categorical distribution analyses across the dataset."""
    col_info = identify_columns(df, schema)
    numeric_results: dict[str, dict] = {}
    percentile_rows: list[dict] = []

    for col in col_info["numeric_cols"]:
        result = numeric_distribution(df[col], str(col), bins=bins)
        numeric_results[str(col)] = result
        row = {"column": str(col)}
        row.update(result["percentiles"])
        percentile_rows.append(row)

    categorical_results: dict[str, pd.DataFrame] = {}
    for col in col_info["categorical_cols"]:
        categorical_results[str(col)] = categorical_distribution(df[col], str(col), top_n=top_n)

    percentiles_table = pd.DataFrame(percentile_rows, columns=PERCENTILE_COLUMNS)
    return {
        "numeric": numeric_results,
        "percentiles_table": percentiles_table,
        "categorical": categorical_results,
    }
