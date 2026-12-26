"""Leakage-free data preprocessing utilities for Phase 5 ML pipelines."""

from __future__ import annotations

from dataclasses import dataclass
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from engines._utils import datetime_series, ensure_schema, identify_columns, numeric_series


@dataclass
class PreparedFeatures:
    """Prepared feature matrix, fitted-ready ColumnTransformer, and column metadata."""

    X: pd.DataFrame
    preprocessor: ColumnTransformer
    numeric_cols: list[str]
    categorical_cols: list[str]
    datetime_cols: list[str]
    raw_feature_cols: list[str]


def _extract_datetime_parts(df: pd.DataFrame, dt_cols: list[str]) -> pd.DataFrame:
    """Expand datetime columns into numeric calendar parts without mutating source data."""
    parts = pd.DataFrame(index=df.index)
    for col in dt_cols:
        parsed = datetime_series(df[col])
        parts[f"{col}__year"] = parsed.dt.year.astype(float)
        parts[f"{col}__month"] = parsed.dt.month.astype(float)
        parts[f"{col}__dayofweek"] = parsed.dt.dayofweek.astype(float)
    return parts


def prepare_features(
    df: pd.DataFrame,
    feature_cols: list[str] | None = None,
    target_col: str | None = None,
    schema: pd.DataFrame | None = None,
    scale_numeric: bool = True,
    numeric_only: bool = False,
) -> PreparedFeatures:
    """Build a clean DataFrame and scikit-learn ColumnTransformer for training or inference."""
    schema_df = ensure_schema(df, schema)
    col_info = identify_columns(df, schema_df)
    role_map = col_info["role_map"]
    type_map = col_info["type_map"]
    key_map = col_info["key_map"]

    if feature_cols is None:
        selected = [
            c
            for c in df.columns
            if c != target_col
            and role_map.get(str(c)) != "identifier"
            and not key_map.get(str(c), False)
            and type_map.get(str(c)) not in {"empty", "text"}
        ]
    else:
        selected = [c for c in feature_cols if c in df.columns and c != target_col]

    numeric_cols: list[str] = []
    categorical_cols: list[str] = []
    datetime_cols: list[str] = []

    work = pd.DataFrame(index=df.index)
    for col in selected:
        c_str = str(col)
        inferred = type_map.get(c_str, "text")
        if inferred in {"numeric", "numeric_text"}:
            series = numeric_series(df[col])
            if series.notna().any():
                work[c_str] = series
                numeric_cols.append(c_str)
        elif inferred == "datetime" and not numeric_only:
            datetime_cols.append(c_str)
        elif not numeric_only and inferred in {"categorical", "boolean"}:
            series = df[col].astype("object").where(df[col].notna(), None)
            work[c_str] = series.apply(lambda v: str(v) if v is not None else None)
            categorical_cols.append(c_str)

    if datetime_cols:
        dt_parts = _extract_datetime_parts(df, datetime_cols)
        for col_name in dt_parts.columns:
            if dt_parts[col_name].notna().any():
                work[col_name] = dt_parts[col_name]
                numeric_cols.append(col_name)

    transformers = []
    if numeric_cols:
        num_steps: list[tuple[str, object]] = [("imputer", SimpleImputer(strategy="median"))]
        if scale_numeric:
            num_steps.append(("scaler", StandardScaler()))
        transformers.append(("num", Pipeline(num_steps), numeric_cols))

    if categorical_cols:
        cat_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        transformers.append(("cat", cat_pipe, categorical_cols))

    if not transformers:
        raise ValueError("No usable numeric, datetime, or categorical feature columns found for modeling.")

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
    return PreparedFeatures(
        X=work,
        preprocessor=preprocessor,
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
        datetime_cols=datetime_cols,
        raw_feature_cols=[str(c) for c in selected],
    )


def transform_new_records(
    records_df: pd.DataFrame,
    prepared: PreparedFeatures,
) -> pd.DataFrame:
    """Align and coerce new records into the exact feature schema expected by a fitted pipeline."""
    work = pd.DataFrame(index=records_df.index)
    for col in prepared.numeric_cols:
        if "__" in col and col.rsplit("__", 1)[0] in prepared.datetime_cols:
            continue
        if col in records_df.columns:
            work[col] = numeric_series(records_df[col])
        else:
            work[col] = float("nan")

    if prepared.datetime_cols:
        for dt_col in prepared.datetime_cols:
            if dt_col in records_df.columns:
                parsed = datetime_series(records_df[dt_col])
                for part, vals in (
                    ("year", parsed.dt.year),
                    ("month", parsed.dt.month),
                    ("dayofweek", parsed.dt.dayofweek),
                ):
                    col_name = f"{dt_col}__{part}"
                    if col_name in prepared.numeric_cols:
                        work[col_name] = vals.astype(float)
            else:
                for part in ("year", "month", "dayofweek"):
                    col_name = f"{dt_col}__{part}"
                    if col_name in prepared.numeric_cols:
                        work[col_name] = float("nan")

    for col in prepared.categorical_cols:
        if col in records_df.columns:
            work[col] = records_df[col].apply(lambda v: str(v) if pd.notna(v) else None)
        else:
            work[col] = None

    return work[prepared.numeric_cols + prepared.categorical_cols]
