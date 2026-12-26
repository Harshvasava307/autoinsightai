"""Regression experimentation engine with proper hold-out and CV validation."""

from __future__ import annotations

import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

from engines._utils import numeric_series, safe_float
from engines.feature_importance import extract_feature_importance
from engines.ml_opportunity_detector import MIN_SUPERVISED_ROWS
from engines.ml_preprocessor import prepare_features
from engines.model_evaluator import build_validation_warnings, evaluate_regression


def _candidate_regressors(random_state: int) -> dict[str, object]:
    return {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=1.0),
        "Decision Tree Regressor": DecisionTreeRegressor(max_depth=6, random_state=random_state),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=120, max_depth=10, random_state=random_state, n_jobs=1
        ),
        "Gradient Boosting Regressor": GradientBoostingRegressor(
            n_estimators=100, learning_rate=0.08, max_depth=3, random_state=random_state
        ),
    }


def run_regression(
    df: pd.DataFrame,
    target_col: str,
    feature_cols: list[str] | None = None,
    schema: pd.DataFrame | None = None,
    test_size: float = 0.25,
    random_state: int = 42,
) -> dict:
    """Train, validate, and compare regression models without mutating source data."""
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in dataset.")

    y_all = numeric_series(df[target_col])
    valid_mask = y_all.notna()
    clean_df = df.loc[valid_mask].copy()
    y = y_all.loc[valid_mask].to_numpy(dtype=float)

    n_rows = len(clean_df)
    if n_rows < MIN_SUPERVISED_ROWS:
        raise ValueError(
            f"Regression requires at least {MIN_SUPERVISED_ROWS} valid rows for honest validation (got {n_rows})."
        )

    prepared = prepare_features(
        clean_df, feature_cols=feature_cols, target_col=target_col, schema=schema, scale_numeric=True
    )
    X_train, X_test, y_train, y_test = train_test_split(
        prepared.X, y, test_size=test_size, random_state=random_state
    )

    cv_folds = 5 if len(X_train) >= 25 else (3 if len(X_train) >= 12 else 0)
    cv = KFold(n_splits=cv_folds, shuffle=True, random_state=random_state) if cv_folds else None

    leaderboard_rows = []
    fitted_pipelines: dict[str, Pipeline] = {}
    best_name = None
    best_key = float("inf")
    best_metrics = None
    best_train_r2 = None
    best_preds = None

    for name, estimator in _candidate_regressors(random_state).items():
        pipe = Pipeline([("preprocessor", prepared.preprocessor), ("model", estimator)])
        pipe.fit(X_train, y_train)
        train_preds = pipe.predict(X_train)
        test_preds = pipe.predict(X_test)

        train_metrics = evaluate_regression(y_train, train_preds)
        test_metrics = evaluate_regression(y_test, test_preds)

        cv_rmse = cv_r2 = None
        if cv is not None:
            cv_scores = cross_val_score(
                Pipeline([("preprocessor", prepared.preprocessor), ("model", estimator)]),
                X_train,
                y_train,
                cv=cv,
                scoring="neg_root_mean_squared_error",
            )
            cv_rmse = safe_float(float(-cv_scores.mean()), 4)
            r2_scores = cross_val_score(
                Pipeline([("preprocessor", prepared.preprocessor), ("model", estimator)]),
                X_train,
                y_train,
                cv=cv,
                scoring="r2",
            )
            cv_r2 = safe_float(float(r2_scores.mean()), 4)

        leaderboard_rows.append(
            {
                "model": name,
                "test_r2": test_metrics["r2"],
                "test_rmse": test_metrics["rmse"],
                "test_mae": test_metrics["mae"],
                "test_mape_pct": test_metrics["mape_pct"],
                "train_r2": train_metrics["r2"],
                "cv_rmse": cv_rmse,
                "cv_r2": cv_r2,
            }
        )
        fitted_pipelines[name] = pipe

        # Rank by lowest hold-out RMSE.
        score_key = test_metrics["rmse"] if test_metrics["rmse"] is not None else float("inf")
        if score_key < best_key:
            best_key = score_key
            best_name = name
            best_metrics = test_metrics
            best_train_r2 = train_metrics["r2"]
            best_preds = test_preds

    leaderboard = pd.DataFrame(leaderboard_rows).sort_values("test_rmse", ascending=True).reset_index(drop=True)
    best_pipeline = fitted_pipelines[best_name]
    importance = extract_feature_importance(
        best_pipeline, prepared.raw_feature_cols, categorical_cols=prepared.categorical_cols
    )

    predictions_preview = pd.DataFrame(
        {
            "actual": pd.Series(y_test).round(4),
            "predicted": pd.Series(best_preds).round(4),
            "error": pd.Series(y_test - best_preds).round(4),
        }
    ).head(30)

    warnings = build_validation_warnings(
        "regression",
        n_rows=n_rows,
        n_test=len(X_test),
        train_score=best_train_r2,
        test_score=best_metrics["r2"],
    )

    return {
        "task_type": "regression",
        "target": str(target_col),
        "best_model_name": best_name,
        "best_pipeline": best_pipeline,
        "prepared": prepared,
        "metrics": best_metrics,
        "leaderboard": leaderboard,
        "feature_importance": importance,
        "validation_preview": predictions_preview,
        "confusion_matrix": None,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "cv_folds": cv_folds,
        "warnings": warnings,
    }
