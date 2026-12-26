import numpy as np
import pandas as pd

from engines import (
    ExperimentResult,
    detect_ml_opportunities,
    predict_records,
    run_auto_ml,
    run_ml_experiment,
)


def _synthetic_car_sales(n: int = 80) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    category = rng.choice(["Sedan", "SUV", "Coupe"], size=n)
    state = rng.choice(["CA", "NY", "TX"], size=n)
    mileage = rng.uniform(5000, 95000, size=n).round(0)
    age_years = rng.integers(0, 10, size=n)
    cat_bonus = np.where(category == "SUV", 14000, np.where(category == "Coupe", 9000, 0))
    price = (62000 + cat_bonus - 0.25 * mileage - 2200 * age_years + rng.normal(0, 2200, size=n)).round(2)
    purchased = np.where(price < 52000, "Yes", "No")

    # Inject a few missing values to verify preprocessing handles NaNs cleanly.
    mileage_with_na = mileage.astype(float)
    mileage_with_na[[2, 17, 35]] = np.nan

    return pd.DataFrame(
        {
            "Listing ID": np.arange(1, n + 1),
            "Category": category,
            "State": state,
            "Mileage": mileage_with_na,
            "AgeYears": age_years,
            "Price": price,
            "Purchased": purchased,
        }
    )


def test_ml_opportunity_detector_finds_all_three_tasks():
    df = _synthetic_car_sales(60)
    detected = detect_ml_opportunities(df)
    opps = detected["opportunities"]
    task_types = {o.task_type for o in opps}
    assert {"regression", "classification", "clustering"} <= task_types
    # Identifier column must never be suggested as a target.
    assert all(o.target != "Listing ID" for o in opps)
    assert any("causation" in n.lower() for n in detected["notes"])


def test_regression_experiment_validates_and_predicts():
    df = _synthetic_car_sales(80)
    exp = run_ml_experiment(df, task_type="regression", target_col="Price", dataset_name="Cars")
    assert isinstance(exp, ExperimentResult)
    assert exp.metrics["r2"] > 0.75
    assert exp.metrics["rmse"] is not None
    assert exp.n_test > 0 and exp.cv_folds >= 3
    assert len(exp.leaderboard) == 5
    assert not exp.feature_importance.empty
    assert any("causation" in w.lower() for w in exp.warnings)

    preds = predict_records(
        exp,
        {"Category": "SUV", "State": "CA", "Mileage": 15000, "AgeYears": 1, "Purchased": "No"},
    )
    assert "prediction" in preds.columns
    assert 40000 < float(preds.iloc[0]["prediction"]) < 95000


def test_classification_experiment_validates_and_predicts():
    df = _synthetic_car_sales(80)
    exp = run_ml_experiment(df, task_type="classification", target_col="Purchased", dataset_name="Cars")
    assert exp.metrics["accuracy"] > 0.75
    assert exp.metrics["f1"] > 0.75
    assert exp.confusion_matrix is not None
    assert len(exp.leaderboard) == 4
    assert not exp.feature_importance.empty

    preds = exp.predict({"Category": "Sedan", "State": "TX", "Mileage": 80000, "AgeYears": 8, "Price": 28000})
    assert preds.iloc[0]["prediction"] in {"Yes", "No"}
    assert "confidence_pct" in preds.columns


def test_clustering_experiment_profiles_and_predicts():
    df = _synthetic_car_sales(60)
    exp = run_ml_experiment(df, task_type="clustering", dataset_name="Cars")
    assert exp.metrics["n_clusters"] >= 2
    assert exp.metrics["silhouette"] is not None
    assert "cluster" in exp.cluster_assignments.columns
    assert int(exp.validation_preview["count"].sum()) == len(df)
    assert any("causation" in w.lower() for w in exp.warnings)

    preds = exp.predict({"Mileage": 20000, "AgeYears": 1, "Price": 70000})
    assert "predicted_cluster" in preds.columns


def test_auto_ml_and_small_dataset_honest_refusal():
    df = _synthetic_car_sales(60)
    opps, exp, notes = run_auto_ml(df, dataset_name="Auto Cars")
    assert opps and exp is not None
    assert "VALIDATION METRICS" in exp.summary_text()

    tiny = pd.DataFrame({"A": [1, 2, 3], "B": [4, 5, 6]})
    tiny_opps, tiny_exp, tiny_notes = run_auto_ml(tiny, dataset_name="Tiny")
    assert not tiny_opps
    assert tiny_exp is None
    assert any("at least" in n.lower() for n in tiny_notes)
