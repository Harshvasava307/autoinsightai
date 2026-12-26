"""Outlier detection engine using IQR and Z-score methods."""

from __future__ import annotations

import numpy as np
import pandas as pd

from engines._utils import (
    context_columns,
    format_number,
    identify_columns,
    numeric_series,
    safe_float,
)

SUMMARY_COLUMNS = [
    "column",
    "semantic_role",
    "valid_count",
    "iqr_lower",
    "iqr_upper",
    "iqr_outliers",
    "iqr_outlier_pct",
    "zscore_outliers",
    "zscore_outlier_pct",
    "status",
]


def detect_outliers_iqr(
    df: pd.DataFrame,
    column: str,
    multiplier: float = 1.5,
    ctx_cols: list | None = None,
    max_rows: int = 50,
) -> dict:
    """Detect outliers in a column using the Tukey IQR fence method."""
    numeric = numeric_series(df[column])
    clean = numeric.dropna()
    n = len(clean)
    if n < 4:
        return {
            "method": "IQR",
            "column": str(column),
            "valid_count": int(n),
            "q1": None,
            "q3": None,
            "iqr": None,
            "lower_bound": None,
            "upper_bound": None,
            "outlier_count": 0,
            "outlier_pct": 0.0,
            "records": pd.DataFrame(),
        }

    q1, q3 = (float(x) for x in np.quantile(clean.to_numpy(dtype=float), [0.25, 0.75]))
    iqr = q3 - q1
    lower = q1 - multiplier * iqr
    upper = q3 + multiplier * iqr

    mask = (clean < lower) | (clean > upper)
    outlier_idx = clean.index[mask]
    count = int(len(outlier_idx))
    pct = round(count / n * 100.0, 2) if n else 0.0

    records = _build_records(
        df,
        clean,
        outlier_idx,
        column,
        method="IQR",
        ctx_cols=ctx_cols or [],
        scores=None,
        lower=lower,
        upper=upper,
        max_rows=max_rows,
    )

    return {
        "method": "IQR",
        "column": str(column),
        "valid_count": int(n),
        "q1": safe_float(q1),
        "q3": safe_float(q3),
        "iqr": safe_float(iqr),
        "lower_bound": safe_float(lower),
        "upper_bound": safe_float(upper),
        "outlier_count": count,
        "outlier_pct": pct,
        "records": records,
    }


def detect_outliers_zscore(
    df: pd.DataFrame,
    column: str,
    threshold: float = 3.0,
    ctx_cols: list | None = None,
    max_rows: int = 50,
) -> dict:
    """Detect outliers in a column using sample Z-scores (|z| > threshold)."""
    numeric = numeric_series(df[column])
    clean = numeric.dropna()
    n = len(clean)
    if n < 3:
        return {
            "method": "Z-score",
            "column": str(column),
            "valid_count": int(n),
            "mean": None,
            "std_dev": None,
            "threshold": threshold,
            "outlier_count": 0,
            "outlier_pct": 0.0,
            "records": pd.DataFrame(),
        }

    arr = clean.to_numpy(dtype=float)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1))
    if std == 0.0:
        return {
            "method": "Z-score",
            "column": str(column),
            "valid_count": int(n),
            "mean": safe_float(mean),
            "std_dev": 0.0,
            "threshold": threshold,
            "outlier_count": 0,
            "outlier_pct": 0.0,
            "records": pd.DataFrame(),
        }

    zscores = pd.Series((arr - mean) / std, index=clean.index)
    mask = zscores.abs() > threshold
    outlier_idx = clean.index[mask]
    count = int(len(outlier_idx))
    pct = round(count / n * 100.0, 2) if n else 0.0

    records = _build_records(
        df,
        clean,
        outlier_idx,
        column,
        method="Z-score",
        ctx_cols=ctx_cols or [],
        scores=zscores,
        lower=mean - threshold * std,
        upper=mean + threshold * std,
        max_rows=max_rows,
    )

    return {
        "method": "Z-score",
        "column": str(column),
        "valid_count": int(n),
        "mean": safe_float(mean),
        "std_dev": safe_float(std),
        "threshold": threshold,
        "outlier_count": count,
        "outlier_pct": pct,
        "records": records,
    }


def _build_records(
    df: pd.DataFrame,
    clean: pd.Series,
    outlier_idx: pd.Index,
    column: str,
    method: str,
    ctx_cols: list,
    scores: pd.Series | None,
    lower: float,
    upper: float,
    max_rows: int,
) -> pd.DataFrame:
    if len(outlier_idx) == 0:
        return pd.DataFrame()

    rows = []
    for idx in outlier_idx:
        val = float(clean.loc[idx])
        direction = "High" if val > upper else "Low"
        distance = (val - upper) if val > upper else (lower - val)
        context_parts = [
            f"{c}={df.at[idx, c]}" for c in ctx_cols if c in df.columns and pd.notna(df.at[idx, c])
        ]
        rows.append(
            {
                "column": str(column),
                "method": method,
                "row_index": idx,
                "value": safe_float(val),
                "direction": direction,
                "z_score": safe_float(scores.loc[idx], decimals=3) if scores is not None else None,
                "distance_from_bound": safe_float(distance),
                "context": ", ".join(context_parts) if context_parts else "",
            }
        )

    out = pd.DataFrame(rows)
    out = out.sort_values(by="distance_from_bound", ascending=False).head(max_rows).reset_index(drop=True)
    return out


def detect_outliers(
    df: pd.DataFrame,
    schema: pd.DataFrame | None = None,
    iqr_multiplier: float = 1.5,
    z_threshold: float = 3.0,
    max_sample_rows: int = 100,
) -> dict:
    """Run IQR and Z-score outlier detection across all non-identifier numeric columns."""
    col_info = identify_columns(df, schema)
    role_map = col_info["role_map"]

    summary_rows = []
    by_column: dict[str, dict] = {}
    all_records: list[pd.DataFrame] = []
    insights: list[str] = []

    for col in col_info["measure_cols"]:
        ctx_cols = context_columns(df, col, col_info, limit=3)
        iqr_res = detect_outliers_iqr(
            df, col, multiplier=iqr_multiplier, ctx_cols=ctx_cols, max_rows=50
        )
        z_res = detect_outliers_zscore(
            df, col, threshold=z_threshold, ctx_cols=ctx_cols, max_rows=50
        )
        by_column[str(col)] = {"iqr": iqr_res, "zscore": z_res}

        if iqr_res["outlier_count"] > 0 or z_res["outlier_count"] > 0:
            status = "Outliers detected"
            if iqr_res["outlier_count"] > 0:
                insights.append(
                    f"Unusual {col} observations: {iqr_res['outlier_count']} by IQR "
                    f"(outside {format_number(iqr_res['lower_bound'])} to {format_number(iqr_res['upper_bound'])})."
                )
            elif z_res["outlier_count"] > 0:
                insights.append(
                    f"Unusual {col} observations: {z_res['outlier_count']} by Z-score (|z| > {z_threshold})."
                )
        else:
            status = "No outliers detected"

        summary_rows.append(
            {
                "column": str(col),
                "semantic_role": role_map.get(str(col), "unknown"),
                "valid_count": iqr_res["valid_count"],
                "iqr_lower": iqr_res["lower_bound"],
                "iqr_upper": iqr_res["upper_bound"],
                "iqr_outliers": iqr_res["outlier_count"],
                "iqr_outlier_pct": iqr_res["outlier_pct"],
                "zscore_outliers": z_res["outlier_count"],
                "zscore_outlier_pct": z_res["outlier_pct"],
                "status": status,
            }
        )

        if not iqr_res["records"].empty:
            all_records.append(iqr_res["records"])
        if not z_res["records"].empty:
            all_records.append(z_res["records"])

    summary_df = pd.DataFrame(summary_rows, columns=SUMMARY_COLUMNS)
    if all_records:
        observations = pd.concat(all_records, ignore_index=True)
        observations = observations.sort_values(
            by=["distance_from_bound"], ascending=False
        ).head(max_sample_rows).reset_index(drop=True)
    else:
        observations = pd.DataFrame(
            columns=[
                "column",
                "method",
                "row_index",
                "value",
                "direction",
                "z_score",
                "distance_from_bound",
                "context",
            ]
        )

    return {
        "summary": summary_df,
        "by_column": by_column,
        "observations": observations,
        "insights": insights,
    }
