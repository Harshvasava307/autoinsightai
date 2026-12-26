from itertools import combinations
import pandas as pd

def _normalized_values(series, limit=20000):
    values = series.dropna()
    if len(values) > limit:
        values = values.sample(limit, random_state=42)
    return set(values.astype(str).str.strip().str.lower())

def detect_relationships(datasets: dict, min_overlap=0.50, min_shared=2):
    """
    Compare columns across datasets and return relationship candidates.
    Sampling limits value comparison cost. Suggestions are not automatic joins.
    """
    results = []
    names = list(datasets.keys())

    for left_name, right_name in combinations(names, 2):
        left_df, right_df = datasets[left_name], datasets[right_name]
        left_columns = {str(c).strip().lower(): c for c in left_df.columns}
        right_columns = {str(c).strip().lower(): c for c in right_df.columns}
        common = set(left_columns) & set(right_columns)

        for common_name in common:
            left_col = left_columns[common_name]
            right_col = right_columns[common_name]
            left_s = left_df[left_col]
            right_s = right_df[right_col]

            # Skip incompatible types except where both are object-like.
            left_numeric = pd.api.types.is_numeric_dtype(left_s)
            right_numeric = pd.api.types.is_numeric_dtype(right_s)
            if left_numeric != right_numeric:
                continue

            left_values = _normalized_values(left_s)
            right_values = _normalized_values(right_s)
            if not left_values or not right_values:
                continue

            intersection = left_values & right_values
            overlap_min = len(intersection) / max(min(len(left_values), len(right_values)), 1)
            containment_left = len(intersection) / max(len(left_values), 1)
            containment_right = len(intersection) / max(len(right_values), 1)

            if len(intersection) < min_shared or overlap_min < min_overlap:
                continue

            left_unique = left_s.dropna().is_unique
            right_unique = right_s.dropna().is_unique

            if left_unique and right_unique:
                cardinality = "One-to-one candidate"
            elif left_unique:
                cardinality = "One-to-many candidate"
            elif right_unique:
                cardinality = "Many-to-one candidate"
            else:
                cardinality = "Many-to-many candidate"

            # Candidate score combines column-name match and sampled value overlap.
            score = min(100.0, round((0.45 * 100) + (0.55 * overlap_min * 100), 1))
            results.append({
                "left_dataset": left_name,
                "left_column": str(left_col),
                "right_dataset": right_name,
                "right_column": str(right_col),
                "shared_values_sampled": len(intersection),
                "left_containment_pct": round(containment_left * 100, 1),
                "right_containment_pct": round(containment_right * 100, 1),
                "cardinality_candidate": cardinality,
                "confidence_score": score,
                "recommendation": "Review values and business meaning before joining",
            })

    return pd.DataFrame(results)
