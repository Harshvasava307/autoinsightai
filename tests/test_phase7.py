import pandas as pd

from engines import (
    answer_question,
    detect_business_anomalies,
    generate_insights,
    run_ml_experiment,
    suggest_questions,
)
from tests.test_phase3 import _sample_sales_df
from tests.test_phase5 import _synthetic_car_sales


def test_business_anomaly_detection_flags_outliers_spikes_and_quality():
    df = _sample_sales_df().copy()
    # Add heavy missingness on a new column and then duplicate row 0.
    df["Notes"] = ["VIP"] + [None] * (len(df) - 1)
    df = pd.concat([df, df.iloc[[0]]], ignore_index=True)

    anomalies = detect_business_anomalies(df)
    categories = {a.category for a in anomalies}
    assert "Value Outlier" in categories
    assert "Data Quality" in categories
    assert any("duplicate" in a.title.lower() for a in anomalies)
    assert any("Notes" in a.title for a in anomalies)


def test_insights_engine_prioritizes_and_explains_grounded_findings():
    df = _sample_sales_df()
    # Replace NY with Gujarat to mirror the exact business narrative scenario.
    df["State"] = df["State"].replace({"NY": "Gujarat"})

    briefing = generate_insights(df, dataset_name="BMW Sales")
    assert briefing.executive_summary
    assert briefing.insights
    # Verify insights are sorted descending by priority score.
    scores = [i.score for i in briefing.insights]
    assert scores == sorted(scores, reverse=True)
    # Gujarat leads Sales and must be explained with exact evidence & recommendation.
    gujarat_insights = [i for i in briefing.insights if "Gujarat" in i.title or "Gujarat" in i.explanation]
    assert gujarat_insights
    assert "552,000" in gujarat_insights[0].explanation
    assert gujarat_insights[0].recommendation
    assert any("causation" in c.lower() for c in briefing.caveats)


def test_insights_include_ml_findings():
    df = _synthetic_car_sales(60)
    exp = run_ml_experiment(df, task_type="regression", target_col="Price", dataset_name="Cars")
    briefing = generate_insights(df, dataset_name="Cars", ml_experiment=exp)
    ml_items = [i for i in briefing.insights if i.category == "Predictive ML"]
    assert ml_items
    assert exp.best_model_name in ml_items[0].title


def test_qa_engine_answers_grounded_questions_and_refuses_unknowns():
    df = _sample_sales_df()
    suggestions = suggest_questions(df)
    assert len(suggestions) >= 4

    r1 = answer_question("Which state has the highest sales?", df, "BMW Sales")
    assert r1.grounded and "NY" in r1.answer and "552,000" in r1.answer
    assert r1.table is not None and not r1.table.empty

    r2 = answer_question("What is the average price by category?", df, "BMW Sales")
    assert r2.grounded and "Luxury" in r2.answer

    r3 = answer_question("Show monthly sales trend", df, "BMW Sales")
    assert r3.grounded and "2026-01" in r3.answer and "2026-04" in r3.answer

    r4 = answer_question("What is the correlation between price and sales?", df, "BMW Sales")
    assert r4.grounded and "causation" in r4.answer.lower()

    r5 = answer_question("Are there any unusual price values?", df, "BMW Sales")
    assert r5.grounded and "290,000" in r5.answer

    r6 = answer_question("Which columns have missing values?", df, "BMW Sales")
    assert r6.grounded and "no missing" in r6.answer.lower()

    r7 = answer_question("What will the weather be on Mars tomorrow?", df, "BMW Sales")
    assert not r7.grounded
    assert r7.suggested_questions


def test_insights_and_qa_handle_empty_dataset():
    empty = pd.DataFrame()
    briefing = generate_insights(empty, dataset_name="Empty")
    assert briefing.insights == []
    resp = answer_question("Total sales?", empty, "Empty")
    assert not resp.grounded
