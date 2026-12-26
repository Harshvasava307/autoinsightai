"""DataFrame memory optimization utilities for large datasets."""

from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
import pandas as pd
from pandas.api import types as ptypes


@dataclass
class MemoryReport:
    """Summary of memory savings achieved by optimize_dataframe()."""

    before_mb: float
    after_mb: float
    saved_mb: float
    saved_pct: float
    changes: list[str] = field(default_factory=list)


def optimize_dataframe(
    df: pd.DataFrame,
    downcast_float: bool = False,
    convert_categories: bool = True,
    category_ratio_threshold: float = 0.5,
    min_rows_for_category: int = 100,
) -> tuple[pd.DataFrame, MemoryReport]:
    """Return a memory-optimized copy of df without mutating the original DataFrame."""
    before_bytes = int(df.memory_usage(deep=True).sum()) if len(df.columns) else 0
    optimized = df.copy()
    changes: list[str] = []

    if optimized.empty:
        mb = before_bytes / (1024**2)
        return optimized, MemoryReport(mb, mb, 0.0, 0.0, changes)

    n_rows = len(optimized)
    for col in optimized.columns:
        series = optimized[col]
        orig_dtype = str(series.dtype)

        if ptypes.is_integer_dtype(series) and not ptypes.is_bool_dtype(series):
            # Safe integer downcast keeping exact values.
            c_min, c_max = series.min(), series.max()
            if pd.notna(c_min) and pd.notna(c_max):
                has_na = bool(series.isna().any())
                if not has_na:
                    for target in (np.int8, np.int16, np.int32):
                        info = np.iinfo(target)
                        if c_min >= info.min and c_max <= info.max:
                            if series.dtype != target:
                                optimized[col] = series.astype(target)
                                changes.append(f"{col}: {orig_dtype} -> {target.__name__}")
                            break
        elif downcast_float and ptypes.is_float_dtype(series):
            if series.dtype == np.float64:
                c_min, c_max = series.min(), series.max()
                if pd.notna(c_min) and pd.notna(c_max):
                    f32 = np.finfo(np.float32)
                    if c_min >= f32.min and c_max <= f32.max:
                        optimized[col] = series.astype(np.float32)
                        changes.append(f"{col}: float64 -> float32")
        elif (
            convert_categories
            and n_rows >= min_rows_for_category
            and (ptypes.is_object_dtype(series) or ptypes.is_string_dtype(series))
        ):
            n_unique = int(series.nunique(dropna=True))
            if 1 <= n_unique and (n_unique / n_rows) <= category_ratio_threshold:
                optimized[col] = series.astype("category")
                changes.append(f"{col}: {orig_dtype} -> category ({n_unique} unique)")

    after_bytes = int(optimized.memory_usage(deep=True).sum())
    before_mb = before_bytes / (1024**2)
    after_mb = after_bytes / (1024**2)
    saved_mb = max(0.0, before_mb - after_mb)
    saved_pct = (saved_mb / before_mb * 100.0) if before_mb > 0 else 0.0

    return optimized, MemoryReport(
        before_mb=round(before_mb, 3),
        after_mb=round(after_mb, 3),
        saved_mb=round(saved_mb, 3),
        saved_pct=round(saved_pct, 1),
        changes=changes,
    )
