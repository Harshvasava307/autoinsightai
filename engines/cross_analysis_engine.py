"""Cross-analysis engine: cross-tabulations and pivot summaries."""

from __future__ import annotations

from itertools import combinations
import pandas as pd

from engines._utils import identify_columns, numeric_series


def _clip_top_categories(series: pd.Series, limit: int) -> pd.Series:
    counts = series.value_counts(dropna=True)
    if len(counts) <= limit:
        return series
    keep = set(counts.head(limit).index)
    return series.where(series.isin(keep), other="<Other>")


def build_crosstab(
    df: pd.DataFrame,
    row_col: str,
    col_col: str,
    normalize: str | bool = False,
    max_rows: int = 15,
    max_cols: int = 10,
) -> pd.DataFrame:
    """Create a cross-tabulation table between two categorical columns with margins."""
    if row_col not in df.columns or col_col not in df.columns:
        raise ValueError(f"Columns '{row_col}' and '{col_col}' must exist in dataset.")

    rows = _clip_top_categories(df[row_col].dropna().astype(str), max_rows)
    cols = _clip_top_categories(df[col_col].dropna().astype(str), max_cols)
    aligned = pd.DataFrame({str(row_col): rows, str(col_col): cols}).dropna()
    if aligned.empty:
        return pd.DataFrame()

    ct = pd.crosstab(
        aligned[str(row_col)],
        aligned[str(col_col)],
        margins=True,
        margins_name="Total",
        normalize=normalize,
    )
    if normalize:
        ct = (ct * 100.0).round(2)
    return ct.reset_index()


def build_pivot(
    df: pd.DataFrame,
    row_col: str,
    col_col: str,
    value_col: str,
    aggfunc: str = "sum",
    max_rows: int = 15,
    max_cols: int = 10,
) -> pd.DataFrame:
    """Create a pivot summary table (row_col × col_col) aggregated over numeric value_col."""
    for c in (row_col, col_col, value_col):
        if c not in df.columns:
            raise ValueError(f"Column '{c}' must exist in dataset.")

    work = pd.DataFrame(
        {
            str(row_col): df[row_col].astype("object"),
            str(col_col): df[col_col].astype("object"),
            "__val__": numeric_series(df[value_col]),
        }
    ).dropna()
    if work.empty:
        return pd.DataFrame()

    work[str(row_col)] = _clip_top_categories(work[str(row_col)].astype(str), max_rows)
    work[str(col_col)] = _clip_top_categories(work[str(col_col)].astype(str), max_cols)

    pivot = pd.pivot_table(
        work,
        values="__val__",
        index=str(row_col),
        columns=str(col_col),
        aggfunc=aggfunc,
        fill_value=0.0 if aggfunc in {"sum", "count"} else float("nan"),
        margins=True,
        margins_name="Total",
    )
    pivot = pivot.round(2).reset_index()
    pivot.columns.name = None
    return pivot


def run_cross_analysis(
    df: pd.DataFrame,
    schema: pd.DataFrame | None = None,
    max_crosstabs: int = 4,
    max_pivots: int = 4,
    max_rows: int = 15,
    max_cols: int = 10,
) -> dict:
    """Automatically generate informative cross-tabulations and pivot summaries."""
    col_info = identify_columns(df, schema)
    role_map = col_info["role_map"]
    groupable = col_info["groupable_cols"]
    measures = col_info["measure_cols"]

    crosstabs: dict[str, pd.DataFrame] = {}
    pivots: dict[str, pd.DataFrame] = {}

    if df.empty or len(groupable) < 2:
        return {"crosstabs": crosstabs, "pivots": pivots}

    cat_pairs = list(combinations(groupable[:5], 2))

    for row_col, col_col in cat_pairs[:max_crosstabs]:
        title = f"{row_col} × {col_col} (Counts)"
        ct = build_crosstab(df, row_col, col_col, max_rows=max_rows, max_cols=max_cols)
        if not ct.empty:
            crosstabs[title] = ct

    if measures:
        pivot_metrics = list(
            dict.fromkeys(
                col_info["revenue_cols"]
                + col_info["price_cols"]
                + col_info["quantity_cols"]
                + measures
            )
        )[:2]
        created = 0
        for metric in pivot_metrics:
            agg = "mean" if role_map.get(str(metric)) == "price" else "sum"
            verb = "Average" if agg == "mean" else "Total"
            for row_col, col_col in cat_pairs[:2]:
                if created >= max_pivots:
                    break
                title = f"{verb} {metric}: {row_col} × {col_col}"
                pv = build_pivot(
                    df,
                    row_col,
                    col_col,
                    metric,
                    aggfunc=agg,
                    max_rows=max_rows,
                    max_cols=max_cols,
                )
                if not pv.empty:
                    pivots[title] = pv
                    created += 1
            if created >= max_pivots:
                break

    return {"crosstabs": crosstabs, "pivots": pivots}
