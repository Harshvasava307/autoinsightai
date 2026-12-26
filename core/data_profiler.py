import pandas as pd
import numpy as np

def profile_dataframe(df: pd.DataFrame, dataset_name="Dataset") -> str:
    lines = [
        f"DATASET PROFILE: {dataset_name}",
        "=" * 72,
        f"Rows:                 {len(df):,}",
        f"Columns:              {len(df.columns):,}",
        f"Duplicate rows:       {int(df.duplicated().sum()):,}",
        f"Memory usage:         {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB",
        "",
        "COLUMN-LEVEL PROFILE",
        "-" * 72,
    ]

    if df.empty or len(df.columns) == 0:
        lines.append("This dataset has no rows or columns to profile.")
        return "\n".join(lines)

    for col in df.columns:
        series = df[col]
        missing = int(series.isna().sum())
        missing_pct = (missing / len(df) * 100) if len(df) else 0
        unique = int(series.nunique(dropna=True))
        dtype = str(series.dtype)

        lines.extend([
            f"\n[{col}]",
            f"  Data type:          {dtype}",
            f"  Missing values:    {missing:,} ({missing_pct:.2f}%)",
            f"  Unique values:     {unique:,}",
        ])

        if pd.api.types.is_numeric_dtype(series):
            clean = pd.to_numeric(series, errors="coerce").dropna()
            if not clean.empty:
                q1, median, q3 = clean.quantile([0.25, 0.50, 0.75])
                lines.extend([
                    f"  Mean:              {clean.mean():,.4f}",
                    f"  Std. deviation:    {clean.std():,.4f}" if len(clean) > 1 else "  Std. deviation:    N/A (one value)",
                    f"  Minimum:           {clean.min():,.4f}",
                    f"  Q1 (25%):           {q1:,.4f}",
                    f"  Median (Q2):        {median:,.4f}",
                    f"  Q3 (75%):           {q3:,.4f}",
                    f"  Maximum:           {clean.max():,.4f}",
                    f"  IQR:               {q3 - q1:,.4f}",
                ])
        else:
            top = series.dropna().astype(str).value_counts().head(5)
            if not top.empty:
                lines.append("  Top values:")
                for value, count in top.items():
                    lines.append(f"    • {value[:60]}: {count:,}")

    return "\n".join(lines)
