"""Automatically detect regression, classification, and clustering ML opportunities."""

from __future__ import annotations

from dataclasses import dataclass, field
import pandas as pd

from engines._utils import ensure_schema, identify_columns

MIN_SUPERVISED_ROWS = 12
MIN_CLUSTERING_ROWS = 6
MAX_CLASSIFICATION_CLASSES = 10


@dataclass
class MLOpportunity:
    """A recommended ML task detected from dataset structure and schema roles."""

    task_type: str  # "regression" | "classification" | "clustering"
    target: str | None
    features: list[str]
    title: str
    reason: str
    suitability: str  # "Good" | "Limited data" | "Exploratory"
    warnings: list[str] = field(default_factory=list)


def detect_ml_opportunities(
    df: pd.DataFrame,
    schema: pd.DataFrame | None = None,
) -> dict:
    """Return structured opportunities for regression, classification, and clustering."""
    schema_df = ensure_schema(df, schema)
    col_info = identify_columns(df, schema_df)
    role_map = col_info["role_map"]
    type_map = col_info["type_map"]
    key_map = col_info["key_map"]
    n_rows = len(df)

    opportunities: list[MLOpportunity] = []
    notes: list[str] = [
        "ML models capture statistical associations, not causation. Validate on unseen data before acting on predictions."
    ]

    if df.empty or len(df.columns) < 2:
        return {"opportunities": opportunities, "notes": notes}

    # Base usable candidate features (exclude pure identifiers, high-cardinality free text, and all-null cols).
    candidate_features = [
        c
        for c in df.columns
        if role_map.get(str(c)) != "identifier"
        and not key_map.get(str(c), False)
        and type_map.get(str(c)) not in {"empty", "text"}
        and df[c].dropna().nunique() >= 2
    ]

    # 1. Regression opportunities (non-identifier numeric measures).
    for target in col_info["measure_cols"]:
        valid_rows = int(df[target].notna().sum())
        feats = [c for c in candidate_features if c != target]
        if not feats or valid_rows < MIN_SUPERVISED_ROWS:
            continue
        role = role_map.get(str(target), "numeric")
        suitability = "Good" if valid_rows >= 40 else "Limited data"
        warns = []
        if valid_rows < 40:
            warns.append(
                f"Only {valid_rows} non-null rows available; hold-out metrics will have high variance."
            )
        if role == "revenue":
            reason = f"Predict continuous revenue/sales metric '{target}' from available attributes."
        elif role == "price":
            reason = f"Predict continuous price '{target}' from product, category, and transaction attributes."
        else:
            reason = f"Predict numeric variable '{target}' using {len(feats)} candidate feature(s)."
        opportunities.append(
            MLOpportunity(
                task_type="regression",
                target=str(target),
                features=[str(f) for f in feats],
                title=f"Regression: Predict {target}",
                reason=reason,
                suitability=suitability,
                warnings=warns,
            )
        )

    # 2. Classification opportunities (boolean or low-cardinality categorical targets).
    class_targets = [
        c
        for c in col_info["categorical_cols"]
        if 2 <= df[c].dropna().nunique() <= MAX_CLASSIFICATION_CLASSES
    ]
    for target in class_targets:
        clean_t = df[target].dropna()
        valid_rows = int(len(clean_t))
        value_counts = clean_t.astype(str).value_counts()
        min_class = int(value_counts.min()) if not value_counts.empty else 0
        feats = [c for c in candidate_features if c != target]
        if not feats or valid_rows < MIN_SUPERVISED_ROWS or min_class < 2:
            continue
        suitability = "Good" if (valid_rows >= 40 and min_class >= 5) else "Limited data"
        warns = []
        if min_class < 5:
            warns.append(
                f"Smallest class has only {min_class} row(s); stratified validation may be noisy."
            )
        imbalance_ratio = float(value_counts.max() / max(min_class, 1))
        if imbalance_ratio >= 3.0:
            warns.append(
                f"Class imbalance detected (max/min ratio {imbalance_ratio:.1f}x); prefer F1 over raw accuracy."
            )
        opportunities.append(
            MLOpportunity(
                task_type="classification",
                target=str(target),
                features=[str(f) for f in feats],
                title=f"Classification: Predict {target}",
                reason=f"Classify records into {len(value_counts)} '{target}' categories using {len(feats)} feature(s).",
                suitability=suitability,
                warnings=warns,
            )
        )

    # 3. Clustering opportunities (unsupervised segmentation on >= 2 numeric measures).
    cluster_feats = [str(c) for c in col_info["measure_cols"]]
    if len(cluster_feats) >= 2 and n_rows >= MIN_CLUSTERING_ROWS:
        warns = []
        if n_rows < 25:
            warns.append(
                f"Only {n_rows} rows available; treat clusters as exploratory sketches rather than stable segments."
            )
        opportunities.append(
            MLOpportunity(
                task_type="clustering",
                target=None,
                features=cluster_feats,
                title=f"Clustering: Segment records ({len(cluster_feats)} numeric features)",
                reason=f"Group similar records across {', '.join(cluster_feats[:4])}{'...' if len(cluster_feats) > 4 else ''}.",
                suitability="Exploratory",
                warnings=warns,
            )
        )

    def _priority(opp: MLOpportunity) -> tuple[int, int]:
        suit = 0 if opp.suitability == "Good" else (1 if opp.suitability == "Exploratory" else 2)
        task_ord = {"regression": 0, "classification": 1, "clustering": 2}.get(opp.task_type, 3)
        return (suit, task_ord)

    opportunities.sort(key=_priority)

    if not opportunities:
        notes.append(
            f"No suitable ML opportunities found (rows={n_rows}). "
            f"Supervised models need at least {MIN_SUPERVISED_ROWS} rows and clustering needs at least {MIN_CLUSTERING_ROWS} rows with 2+ numeric features."
        )

    return {"opportunities": opportunities, "notes": notes}


def opportunities_to_dataframe(opportunities: list[MLOpportunity]) -> pd.DataFrame:
    """Convert detected opportunities to a display-friendly DataFrame."""
    if not opportunities:
        return pd.DataFrame(columns=["task_type", "target", "feature_count", "suitability", "title", "reason"])
    return pd.DataFrame(
        [
            {
                "task_type": o.task_type.title(),
                "target": o.target or "(Unsupervised)",
                "feature_count": len(o.features),
                "suitability": o.suitability,
                "title": o.title,
                "reason": o.reason,
            }
            for o in opportunities
        ]
    )
