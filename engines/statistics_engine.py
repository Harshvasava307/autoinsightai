"""Descriptive statistics engine for Phase 3."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from engines._utils import identify_columns, numeric_series, safe_float

STAT_COLUMNS = [
    "column",
    "semantic_role",
    "count",
    "missing",
    "mean",
    "median",
    "mode",
    "mode_frequency",
    "variance",
    "std_dev",
    "min",
    "q1",
    "q3",
    "max",
    "iqr",
    "range",
    "skewness",
    "kurtosis",
    "coeff_of_variation_pct",
]


def summarize_column(
    series: pd.Series,
    column_name: str | None = None,
    semantic_role: str = "unknown",
) -> dict:
    """Compute descriptive statistics for a single numeric or numeric-text Series."""
    name = str(column_name if column_name is not None else series.name or "column")
    numeric = numeric_series(series)
    clean = numeric.dropna()
    count = int(len(clean))
    missing = int(numeric.isna().sum())

    base = {
        "column": name,
        "semantic_role": semantic_role,
        "count": count,
        "missing": missing,
        "mean": None,
        "median": None,
        "mode": None,
        "mode_frequency": None,
        "variance": None,
        "std_dev": None,
        "min": None,
        "q1": None,
        "q3": None,
        "max": None,
        "iqr": None,
        "range": None,
        "skewness": None,
        "kurtosis": None,
        "coeff_of_variation_pct": None,
    }
    if count == 0:
        return base

    arr = clean.to_numpy(dtype=float)
    mean_val = float(np.mean(arr))
    median_val = float(np.median(arr))
    min_val = float(np.min(arr))
    max_val = float(np.max(arr))
    q1_val, q3_val = (float(x) for x in np.quantile(arr, [0.25, 0.75]))
    iqr_val = q3_val - q1_val

    # Mode: report smallest mode when a value repeats at least twice.
    value_counts = clean.value_counts()
    top_freq = int(value_counts.iloc[0])
    if top_freq > 1:
        modes = value_counts[value_counts == top_freq].index.sort_values()
        mode_val = float(modes[0])
        mode_freq = top_freq
    else:
        mode_val = None
        mode_freq = 1

    var_val = float(np.var(arr, ddof=1)) if count >= 2 else None
    std_val = float(np.std(arr, ddof=1)) if count >= 2 else None

    is_constant = std_val is None or std_val == 0.0
    skew_val = (
        float(stats.skew(arr, bias=False)) if count >= 3 and not is_constant else None
    )
    kurt_val = (
        float(stats.kurtosis(arr, fisher=True, bias=False))
        if count >= 4 and not is_constant
        else None
    )
    cv_val = (
        abs(std_val / mean_val) * 100.0
        if std_val is not None and mean_val != 0.0
        else None
    )

    base.update(
        {
            "mean": safe_float(mean_val),
            "median": safe_float(median_val),
            "mode": safe_float(mode_val),
            "mode_frequency": mode_freq,
            "variance": safe_float(var_val),
            "std_dev": safe_float(std_val),
            "min": safe_float(min_val),
            "q1": safe_float(q1_val),
            "q3": safe_float(q3_val),
            "max": safe_float(max_val),
            "iqr": safe_float(iqr_val),
            "range": safe_float(max_val - min_val),
            "skewness": safe_float(skew_val),
            "kurtosis": safe_float(kurt_val),
            "coeff_of_variation_pct": safe_float(cv_val, decimals=2),
        }
    )
    return base


def compute_statistics(
    df: pd.DataFrame,
    schema: pd.DataFrame | None = None,
    columns: list[str] | None = None,
) -> pd.DataFrame:
    """Compute descriptive statistics for numeric columns in a DataFrame."""
    if df.empty or len(df.columns) == 0:
        return pd.DataFrame(columns=STAT_COLUMNS)

    col_info = identify_columns(df, schema)
    role_map = col_info["role_map"]
    target_cols = columns if columns is not None else col_info["numeric_cols"]

    rows = [
        summarize_column(df[col], str(col), role_map.get(str(col), "unknown"))
        for col in target_cols
        if col in df.columns
    ]
    return pd.DataFrame(rows, columns=STAT_COLUMNS)
