"""Shared schema and coercion helpers for Phase 3 analytical engines."""

from __future__ import annotations

import math
import re
import numpy as np
import pandas as pd
from pandas.api import types as ptypes

from core.schema_detector import detect_schema

_CURRENCY_RE = re.compile(r"[\s,$€£¥₹]+")


def ensure_schema(df: pd.DataFrame, schema: pd.DataFrame | None = None) -> pd.DataFrame:
    """Return an existing schema DataFrame or detect it from df."""
    if schema is not None:
        return schema
    return detect_schema(df)


def numeric_series(series: pd.Series) -> pd.Series:
    """Return a float Series coerced from numeric or numeric-text values without mutating input."""
    if ptypes.is_numeric_dtype(series) and not ptypes.is_bool_dtype(series):
        return pd.to_numeric(series, errors="coerce").astype(float)
    cleaned = series.astype(str).str.replace(_CURRENCY_RE, "", regex=True)
    cleaned = cleaned.where(series.notna(), np.nan)
    return pd.to_numeric(cleaned, errors="coerce").astype(float)


def datetime_series(series: pd.Series) -> pd.Series:
    """Return a datetime64 Series parsed safely without mutating input."""
    if ptypes.is_datetime64_any_dtype(series):
        return series
    return pd.to_datetime(series, errors="coerce", format="mixed")


def safe_float(value, decimals: int | None = 4) -> float | None:
    """Convert numeric scalars to finite Python floats, returning None for NaN/Inf."""
    if value is None:
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(num):
        return None
    return round(num, decimals) if decimals is not None else num


def identify_columns(
    df: pd.DataFrame,
    schema: pd.DataFrame | None = None,
    max_categories: int = 50,
) -> dict:
    """Classify dataset columns into analysis-ready groups using Phase 2 schema hints."""
    schema_df = ensure_schema(df, schema)
    role_map = {}
    type_map = {}
    key_map = {}
    unique_map = {}

    if not schema_df.empty:
        for _, row in schema_df.iterrows():
            col = row["column"]
            role_map[col] = str(row["semantic_role"])
            type_map[col] = str(row["inferred_type"])
            key_map[col] = bool(row["key_candidate"])
            unique_map[col] = int(row["unique"])

    numeric_cols = [
        c for c in df.columns if type_map.get(str(c)) in {"numeric", "numeric_text"}
    ]
    measure_cols = [
        c
        for c in numeric_cols
        if role_map.get(str(c)) != "identifier" and not key_map.get(str(c), False)
    ]
    # Keep non-empty numeric columns if every numeric column looks like an ID only when needed?
    # Better: leave measure_cols strict so IDs are never summed/correlated by accident.

    datetime_cols = [c for c in df.columns if type_map.get(str(c)) == "datetime"]

    categorical_cols = [
        c
        for c in df.columns
        if type_map.get(str(c)) in {"categorical", "boolean"}
        and not key_map.get(str(c), False)
        and role_map.get(str(c)) != "identifier"
        and 1 <= unique_map.get(str(c), 0) <= max_categories
    ]

    # Prefer multi-valued categoricals for grouping/cross-tabs.
    groupable_cols = [c for c in categorical_cols if unique_map.get(str(c), 0) >= 2]

    # For business rankings (e.g., highest-selling products), also allow text entity
    # columns with moderate cardinality that aren't unique IDs.
    entity_cols = [
        c
        for c in df.columns
        if c not in datetime_cols
        and c not in numeric_cols
        and role_map.get(str(c)) != "identifier"
        and not key_map.get(str(c), False)
        and 2 <= unique_map.get(str(c), 0) <= max_categories
        and (
            role_map.get(str(c)) in {"location", "category", "person_or_entity"}
            or c in groupable_cols
        )
    ]

    # Order groupable/entity columns by business relevance.
    def _group_priority(col) -> tuple[int, int]:
        role = role_map.get(str(col), "unknown")
        order = {
            "location": 0,
            "category": 1,
            "person_or_entity": 2,
            "unknown": 3,
        }
        return (order.get(role, 4), unique_map.get(str(col), 999))

    groupable_cols.sort(key=_group_priority)
    entity_cols.sort(key=_group_priority)

    # Order measures by business relevance.
    def _measure_priority(col) -> tuple[int, str]:
        role = role_map.get(str(col), "unknown")
        order = {
            "revenue": 0,
            "price": 1,
            "quantity": 2,
            "unknown": 3,
        }
        return (order.get(role, 4), str(col).lower())

    measure_cols.sort(key=_measure_priority)

    return {
        "role_map": role_map,
        "type_map": type_map,
        "key_map": key_map,
        "unique_map": unique_map,
        "numeric_cols": numeric_cols,
        "measure_cols": measure_cols,
        "datetime_cols": datetime_cols,
        "categorical_cols": categorical_cols,
        "groupable_cols": groupable_cols,
        "entity_cols": entity_cols,
        "revenue_cols": [c for c in measure_cols if role_map.get(str(c)) == "revenue"],
        "price_cols": [c for c in measure_cols if role_map.get(str(c)) == "price"],
        "quantity_cols": [c for c in measure_cols if role_map.get(str(c)) == "quantity"],
        "location_cols": [c for c in entity_cols if role_map.get(str(c)) == "location"],
        "category_cols": [c for c in entity_cols if role_map.get(str(c)) == "category"],
        "entity_role_cols": [
            c for c in entity_cols if role_map.get(str(c)) == "person_or_entity"
        ],
    }


def format_number(value: float | None, decimals: int = 2) -> str:
    """Format a number concisely for human-readable insights."""
    if value is None or not math.isfinite(value):
        return "N/A"
    if abs(value) >= 1000 and decimals <= 2:
        return f"{value:,.{decimals}f}"
    return f"{value:,.{decimals}f}"


def context_columns(df: pd.DataFrame, target_col: str, col_info: dict, limit: int = 3) -> list:
    """Pick up to `limit` descriptive columns (ID, entity, category, date) for anomaly rows."""
    candidates = []
    role_map = col_info["role_map"]
    for c in df.columns:
        if c == target_col:
            continue
        role = role_map.get(str(c), "unknown")
        if role == "identifier":
            candidates.append((0, c))
        elif role == "person_or_entity":
            candidates.append((1, c))
        elif role == "date":
            candidates.append((2, c))
        elif role in {"category", "location"}:
            candidates.append((3, c))
    candidates.sort(key=lambda item: item[0])
    selected = [c for _, c in candidates[:limit]]
    if not selected:
        selected = [c for c in df.columns if c != target_col][:limit]
    return selected
