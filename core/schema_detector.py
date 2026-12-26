import re
from collections import Counter
import pandas as pd
from pandas.api import types as ptypes

# Conservative semantic hints. These are suggestions, not ground truth.
ROLE_PATTERNS = {
    "identifier": [
        r"(^|[_\s])(id|key|code|number|no)([_\s]|$)",
        r"(customer|client|product|item|order|invoice|transaction|employee|account)[_\s-]*(id|code|number|no)"
    ],
    "date": [r"date", r"time", r"timestamp", r"created", r"updated", r"month", r"year"],
    "revenue": [r"revenue", r"sales", r"turnover", r"amount", r"total"],
    "price": [r"price", r"rate", r"unit[_\s-]*cost", r"cost"],
    "quantity": [r"qty", r"quantity", r"units", r"count"],
    "location": [r"city", r"state", r"country", r"region", r"province", r"location", r"postal", r"zip"],
    "category": [r"category", r"type", r"class", r"segment", r"department", r"status"],
    "person_or_entity": [r"customer", r"client", r"employee", r"vendor", r"supplier", r"product", r"item"],
}

def _name_role(column_name):
    name = re.sub(r"([a-z])([A-Z])", r"\1 \2", str(column_name))
    name = name.lower().replace("-", " ").replace("_", " ")
    matches = []
    for role, patterns in ROLE_PATTERNS.items():
        if any(re.search(pattern, name) for pattern in patterns):
            matches.append(role)
    # Prefer the most useful single label.
    priority = ["identifier", "date", "revenue", "price", "quantity",
                "location", "category", "person_or_entity"]
    return next((role for role in priority if role in matches), "unknown")

def _infer_logical_type(series):
    s = series.dropna()
    if s.empty:
        return "empty"

    if ptypes.is_bool_dtype(series):
        return "boolean"
    if ptypes.is_datetime64_any_dtype(series):
        return "datetime"
    if ptypes.is_numeric_dtype(series):
        return "numeric"

    # Detect boolean-like text.
    normalized = s.astype(str).str.strip().str.lower()
    bool_values = {"true", "false", "yes", "no", "y", "n", "0", "1"}
    if normalized.nunique() <= 2 and set(normalized.unique()).issubset(bool_values):
        return "boolean"

    # Detect date-like text conservatively.
    if len(s) >= 3:
        sample = s.astype(str).head(min(len(s), 100))
        parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
        if parsed.notna().mean() >= 0.85:
            return "datetime"

    # Numeric-looking strings should be surfaced as numeric candidates,
    # but preserve original data and label as numeric_text.
    numeric = pd.to_numeric(s.astype(str).str.replace(",", "", regex=False), errors="coerce")
    if numeric.notna().mean() >= 0.95:
        return "numeric_text"

    unique_ratio = s.nunique(dropna=True) / max(len(s), 1)
    if unique_ratio <= 0.20 or s.nunique(dropna=True) <= 30:
        return "categorical"

    avg_len = s.astype(str).str.len().mean()
    if avg_len >= 40:
        return "text"
    return "categorical" if unique_ratio < 0.80 else "text"

def detect_schema(df: pd.DataFrame) -> pd.DataFrame:
    """Return one row per column with inferred type, semantic role and key hints."""
    rows = []
    row_count = len(df)

    for col in df.columns:
        series = df[col]
        non_null = series.dropna()
        non_null_count = len(non_null)
        unique_count = int(series.nunique(dropna=True))
        uniqueness = (unique_count / non_null_count * 100) if non_null_count else 0.0
        missing_count = int(series.isna().sum())
        logical_type = _infer_logical_type(series)
        semantic_role = _name_role(col)

        is_unique = bool(non_null_count > 0 and unique_count == non_null_count)
        is_float = bool(ptypes.is_float_dtype(series))
        is_measure_role = semantic_role in {"revenue", "price", "quantity", "date"}
        is_key_candidate = bool(
            is_unique
            and missing_count == 0
            and row_count > 0
            and not is_measure_role
            and (
                semantic_role == "identifier"
                or (logical_type in {"numeric", "numeric_text", "categorical"} and not is_float)
            )
        )

        if is_key_candidate:
            key_hint = "Strong candidate"
        elif semantic_role == "identifier":
            key_hint = "Possible identifier (not unique)"
        else:
            key_hint = "No key signal"

        rows.append({
            "column": str(col),
            "physical_type": str(series.dtype),
            "inferred_type": logical_type,
            "semantic_role": semantic_role,
            "rows": row_count,
            "missing": missing_count,
            "unique": unique_count,
            "uniqueness_pct": round(uniqueness, 2),
            "key_candidate": is_key_candidate,
            "key_hint": key_hint,
        })

    return pd.DataFrame(rows)

def classify_dataset(df: pd.DataFrame, schema: pd.DataFrame = None) -> dict:
    """Heuristic dataset classification with explainable signals."""
    schema = schema if schema is not None else detect_schema(df)
    roles = set(schema["semantic_role"]) if not schema.empty else set()
    names = " ".join(schema["column"].str.lower().tolist()) if not schema.empty else ""
    numeric_count = int(schema["inferred_type"].isin(["numeric", "numeric_text"]).sum()) if not schema.empty else 0
    date_count = int((schema["inferred_type"] == "datetime").sum()) if not schema.empty else 0

    candidates = []
    if any(x in names for x in ["order", "invoice", "transaction", "sales"]) or (
        "date" in roles and numeric_count >= 2
    ):
        candidates.append(("Transaction", "Contains transaction-like names or date and numeric measures."))
    if any(x in names for x in ["customer", "client", "member"]):
        candidates.append(("Customer", "Contains customer/client-related columns."))
    if any(x in names for x in ["product", "item", "sku"]):
        candidates.append(("Product", "Contains product/item-related columns."))
    if any(x in names for x in ["stock", "inventory", "warehouse"]):
        candidates.append(("Inventory", "Contains inventory/stock-related columns."))

    if not candidates:
        if len(df) == 0:
            candidates.append(("Empty dataset", "No records are available."))
        elif date_count or numeric_count:
            candidates.append(("Analytical dataset", "Contains dates or numeric measures suitable for analysis."))
        else:
            candidates.append(("Reference dataset", "No strong transactional or entity-specific signals found."))

    primary = candidates[0]
    return {
        "primary_type": primary[0],
        "reason": primary[1],
        "other_signals": [name for name, _ in candidates[1:]],
        "confidence": "Heuristic — review before relying on this label",
    }
