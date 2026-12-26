"""Classification experimentation engine with stratified hold-out and CV validation."""

from __future__ import annotations

import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from engines._utils import safe_float
from engines.feature_importance import extract_feature_importance
from engines.ml_opportunity_detector import MIN_SUPERVISED_ROWS
from engines.ml_preprocessor import prepare_features
from engines.model_evaluator import build_validation_warnings, evaluate_classification


def _candidate_classifiers(random_state: int) -> dict[str, object]:
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=random_state),
        "Decision Tree Classifier": DecisionTreeClassifier(max_depth=6, random_state=random_state),
        "Random Forest Classifier": RandomForestClassifier(
            n_estimators=120, max_depth=10, random_state=random_state, n_jobs=1
        ),
        "Gradient Boosting Classifier": GradientBoostingClassifier(
            n_estimators=100, learning_rate=0.08, max_depth=3, random_state=random_state
        ),
    }


def run_classification(
    df: pd.DataFrame,
    target_col: str,
    feature_cols: list[str] | None = None,
    schema: pd.DataFrame | None = None,
    test_size: float = 0.25,
    random_state: int = 42,
) -> dict:
    """Train, validate, and compare classification models with honest validation metrics."""
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in dataset.")

    valid_mask = df[target_col].notna()
    clean_df = df.loc[valid_mask].copy()
    y = clean_df[target_col].astype(str).to_numpy()
    class_counts = pd.Series(y).value_counts()

    n_rows = len(clean_df)
    if n_rows < MIN_SUPERVISED_ROWS:
        raise ValueError(
            f"Classification requires at least {MIN_SUPERVISED_ROWS} valid rows (got {n_rows})."
        )
    if len(class_counts) < 2:
        raise ValueError("Classification target must contain at least 2 distinct classes.")

    prepared = prepare_features(
        clean_df, feature_cols=feature_cols, target_col=target_col, schema=schema, scale_numeric=True
    )

    min_class_count = int(class_counts.min())
    stratify_y = y if min_class_count >= 2 else None
    # Ensure test split is at least as large as the number of classes when stratified.
    effective_test_size: float | int = test_size
    if stratify_y is not None and int(round(n_rows * test_size)) < len(class_counts):
        if n_rows - len(class_counts) >= len(class_counts):
            effective_test_size = len(class_counts)
        else:
            stratify_y = None

    X_train, X_test, y_train, y_test = train_test_split(
        prepared.X, y, test_size=effective_test_size, random_state=random_state, stratify=stratify_y
    )

    train_min_class = int(pd.Series(y_train).value_counts().min())
    cv_folds = 5 if train_min_class >= 5 else (3 if train_min_class >= 3 else 0)
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state) if cv_folds else None

    all_labels = sorted(class_counts.index.tolist())
    leaderboard_rows = []
    fitted_pipelines: dict[str, Pipeline] = {}
    best_name = None
    best_f1 = -1.0
    best_metrics = None
    best_train_f1 = None
    best_preds = None

    for name, estimator in _candidate_classifiers(random_state).items():
        pipe = Pipeline([("preprocessor", prepared.preprocessor), ("model", estimator)])
        pipe.fit(X_train, y_train)
        train_preds = pipe.predict(X_train)
        test_preds = pipe.predict(X_test)

        train_metrics = evaluate_classification(y_train, train_preds, labels=all_labels)
        test_metrics = evaluate_classification(y_test, test_preds, labels=all_labels)

        cv_f1 = None
        if cv is not None:
            cv_scores = cross_val_score(
                Pipeline([("preprocessor", prepared.preprocessor), ("model", estimator)]),
                X_train,
                y_train,
                cv=cv,
                scoring="f1_weighted",
            )
            cv_f1 = safe_float(float(cv_scores.mean()), 4)

        leaderboard_rows.append(
            {
                "model": name,
                "test_accuracy": test_metrics["accuracy"],
                "test_precision": test_metrics["precision"],
                "test_recall": test_metrics["recall"],
                "test_f1": test_metrics["f1"],
                "train_f1": train_metrics["f1"],
                "cv_f1": cv_f1,
            }
        )
        fitted_pipelines[name] = pipe

        score = test_metrics["f1"] if test_metrics["f1"] is not None else -1.0
        if score > best_f1:
            best_f1 = score
            best_name = name
            best_metrics = test_metrics
            best_train_f1 = train_metrics["f1"]
            best_preds = test_preds

    leaderboard = pd.DataFrame(leaderboard_rows).sort_values("test_f1", ascending=False).reset_index(drop=True)
    best_pipeline = fitted_pipelines[best_name]
    importance = extract_feature_importance(
        best_pipeline, prepared.raw_feature_cols, categorical_cols=prepared.categorical_cols
    )

    preview = pd.DataFrame(
        {
            "actual": pd.Series(y_test),
            "predicted": pd.Series(best_preds),
            "correct": pd.Series(y_test == best_preds),
        }
    ).head(30)

    warnings = build_validation_warnings(
        "classification",
        n_rows=n_rows,
        n_test=len(X_test),
        train_score=best_train_f1,
        test_score=best_metrics["f1"],
    )
    if min_class_count < 3:
        warnings.append(
            f"Smallest class has only {min_class_count} sample(s); metrics on rare classes may be unreliable."
        )

    summary_metrics = {
        "accuracy": best_metrics["accuracy"],
        "precision": best_metrics["precision"],
        "recall": best_metrics["recall"],
        "f1": best_metrics["f1"],
    }

    return {
        "task_type": "classification",
        "target": str(target_col),
        "best_model_name": best_name,
        "best_pipeline": best_pipeline,
        "prepared": prepared,
        "metrics": summary_metrics,
        "leaderboard": leaderboard,
        "feature_importance": importance,
        "validation_preview": preview,
        "confusion_matrix": best_metrics["confusion_matrix"],
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "cv_folds": cv_folds,
        "warnings": warnings,
    }
