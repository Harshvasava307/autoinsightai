"""Correlation engine: Pearson and Spearman correlation matrices and pair analysis."""

from __future__ import annotations

from itertools import combinations
import numpy as np
import pandas as pd
from scipy import stats

from engines._utils import identify_columns, numeric_series, safe_float

PAIR_COLUMNS = [
    "variable_1",
    "variable_2",
    "n_observations",
    "pearson_r",
    "pearson_p",
    "spearman_rho",
    "spearman_p",
    "strength",
    "direction",
    "relationship_note",
]


def _strength_label(r: float | None) -> str:
    if r is None:
        return "Unavailable"
    val = abs(r)
    if val >= 0.80:
        return "Very strong"
    if val >= 0.60:
        return "Strong"
    if val >= 0.40:
        return "Moderate"
    if val >= 0.20:
        return "Weak"
    return "Negligible"


def _direction_label(r: float | None) -> str:
    if r is None or abs(r) < 0.05:
        return "None"
    return "Positive" if r > 0 else "Negative"


def compute_correlations(
    df: pd.DataFrame,
    schema: pd.DataFrame | None = None,
    min_periods: int = 3,
    columns: list[str] | None = None,
) -> dict:
    """Compute Pearson and Spearman correlation matrices and ranked pairwise summaries."""
    col_info = identify_columns(df, schema)
    target_cols = columns if columns is not None else col_info["measure_cols"]
    target_cols = [c for c in target_cols if c in df.columns]

    if len(target_cols) < 2:
        empty_matrix = pd.DataFrame()
        return {
            "pearson_matrix": empty_matrix,
            "spearman_matrix": empty_matrix,
            "pairs": pd.DataFrame(columns=PAIR_COLUMNS),
            "insights": [],
        }

    numeric_df = pd.DataFrame({str(c): numeric_series(df[c]) for c in target_cols})
    col_names = list(numeric_df.columns)

    pearson_matrix = pd.DataFrame(np.nan, index=col_names, columns=col_names, dtype=float)
    spearman_matrix = pd.DataFrame(np.nan, index=col_names, columns=col_names, dtype=float)
    for col in col_names:
        if numeric_df[col].dropna().nunique() > 1:
            pearson_matrix.loc[col, col] = 1.0
            spearman_matrix.loc[col, col] = 1.0

    pair_rows = []
    insights = []

    for c1, c2 in combinations(col_names, 2):
        pair = numeric_df[[c1, c2]].dropna()
        n = int(len(pair))
        pearson_r = pearson_p = spearman_rho = spearman_p = None

        if n >= min_periods and pair[c1].nunique() > 1 and pair[c2].nunique() > 1:
            x = pair[c1].to_numpy(dtype=float)
            y = pair[c2].to_numpy(dtype=float)
            pr, pp = stats.pearsonr(x, y)
            sr, sp = stats.spearmanr(x, y)
            pearson_r = safe_float(pr, decimals=4)
            pearson_p = safe_float(pp, decimals=6)
            spearman_rho = safe_float(sr, decimals=4)
            spearman_p = safe_float(sp, decimals=6)

            pearson_matrix.loc[c1, c2] = pearson_matrix.loc[c2, c1] = pearson_r
            spearman_matrix.loc[c1, c2] = spearman_matrix.loc[c2, c1] = spearman_rho

        primary_r = pearson_r if pearson_r is not None else spearman_rho
        strength = _strength_label(primary_r)
        direction = _direction_label(primary_r)
        if primary_r is None:
            note = "Insufficient variation or paired rows"
        elif direction == "None":
            note = "No meaningful linear association detected"
        else:
            note = f"{strength} {direction.lower()} correlation (correlation does not imply causation)"

        pair_rows.append(
            {
                "variable_1": c1,
                "variable_2": c2,
                "n_observations": n,
                "pearson_r": pearson_r,
                "pearson_p": pearson_p,
                "spearman_rho": spearman_rho,
                "spearman_p": spearman_p,
                "strength": strength,
                "direction": direction,
                "relationship_note": note,
            }
        )

    pairs_df = pd.DataFrame(pair_rows, columns=PAIR_COLUMNS)
    if not pairs_df.empty:
        sort_key = pairs_df["pearson_r"].abs().fillna(-1.0)
        pairs_df = pairs_df.assign(_abs_r=sort_key).sort_values("_abs_r", ascending=False).drop(
            columns=["_abs_r"]
        ).reset_index(drop=True)

        for _, row in pairs_df.head(5).iterrows():
            r_val = row["pearson_r"]
            if r_val is not None and abs(r_val) >= 0.40:
                p_txt = f", p={row['pearson_p']:.4f}" if row["pearson_p"] is not None else ""
                insights.append(
                    f"{row['strength']} {row['direction'].lower()} correlation between "
                    f"{row['variable_1']} and {row['variable_2']} (r={r_val:.3f}{p_txt})."
                )

    return {
        "pearson_matrix": pearson_matrix,
        "spearman_matrix": spearman_matrix,
        "pairs": pairs_df,
        "insights": insights,
    }
